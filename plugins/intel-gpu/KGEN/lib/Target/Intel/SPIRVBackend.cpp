//===----------------------------------------------------------------------===//
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Object emission for SPIR-V (Intel GPU) targets: LLVM's SPIR-V backend writes
// a self-contained module that Level Zero loads with zeModuleCreate.
//
//===----------------------------------------------------------------------===//

#include "Target/Host/HostBackend.h"
#include "Support/SymbolExport.h"
#include "SPIRVTraits.h"

#include "Mojo/ToolCommon/CompilationOptions.h"

#include "SPIRVCommandLine.h"
#include "SPIRVSubtarget.h"
#include "SPIRVTargetMachine.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <mutex>

namespace M::KGEN {
namespace {

/// The SPIR-V extensions Intel's driver supports. LLVM's SPIR-V backend reads
/// `-spirv-ext` from the target machine's library options, which the host does
/// not fill, so they are set on the subtarget directly.
void enableIntelExtensions(llvm::TargetMachine &tm) {
  static const llvm::ExtensionSet extensions = [] {
    std::string names = "+SPV_EXT_shader_atomic_float_add,"
                        "+SPV_EXT_shader_atomic_float_min_max,"
                        "+SPV_INTEL_subgroups,"
                        "+SPV_INTEL_masked_gather_scatter,"
                        "+SPV_EXT_relaxed_printf_string_address_space";
    if (auto extra = llvm::sys::Process::GetEnv("MOJO_SPIRV_EXT"))
      names += "," + *extra;
    llvm::ExtensionSet enabled, disabled;
    if (llvm::Error e = llvm::SPIRVExtensionsParser::parse(names, enabled, disabled))
      llvm::report_fatal_error(std::move(e));
    return enabled;
  }();
  auto &spirv = static_cast<llvm::SPIRVTargetMachine &>(tm);
  const_cast<llvm::SPIRVSubtarget *>(spirv.getSubtargetImpl())
      ->initAvailableExtensions(extensions);
}

/// Rewrites llvm.vector.splice.{left,right}, which the SPIR-V backend cannot
/// select, as shuffles of fixed-length vectors.
void expandVectorSplices(llvm::Module &module) {
  llvm::SmallVector<llvm::IntrinsicInst *> splices;
  for (llvm::Function &func : module)
    for (llvm::Instruction &inst : llvm::instructions(func))
      if (auto *ii = llvm::dyn_cast<llvm::IntrinsicInst>(&inst))
        if ((ii->getIntrinsicID() == llvm::Intrinsic::vector_splice_left ||
             ii->getIntrinsicID() == llvm::Intrinsic::vector_splice_right) &&
            llvm::isa<llvm::FixedVectorType>(ii->getType()))
          splices.push_back(ii);
  for (llvm::IntrinsicInst *ii : splices) {
    llvm::IRBuilder<> b(ii);
    bool left = ii->getIntrinsicID() == llvm::Intrinsic::vector_splice_left;
    llvm::Value *v1 = ii->getArgOperand(0), *v2 = ii->getArgOperand(1);
    llvm::Value *off = ii->getArgOperand(2);
    unsigned n = llvm::cast<llvm::FixedVectorType>(ii->getType())->getNumElements();
    llvm::Value *result;
    if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(off)) {
      uint64_t start = left ? c->getZExtValue() : n - c->getZExtValue();
      llvm::SmallVector<int> mask;
      for (unsigned i = 0; i < n; ++i)
        mask.push_back(start + i);
      result = b.CreateShuffleVector(v1, v2, mask);
    } else {
      llvm::Value *nv = b.getInt32(n);
      llvm::Value *start = left ? off : b.CreateSub(nv, off);
      result = llvm::PoisonValue::get(ii->getType());
      for (unsigned i = 0; i < n; ++i) {
        llvm::Value *idx = b.CreateAdd(start, b.getInt32(i));
        llvm::Value *inV1 = b.CreateICmpULT(idx, nv);
        llvm::Value *e = b.CreateSelect(
            inV1, b.CreateExtractElement(v1, idx),
            b.CreateExtractElement(v2, b.CreateSub(idx, nv)));
        result = b.CreateInsertElement(result, e, i);
      }
    }
    ii->replaceAllUsesWith(result);
    ii->eraseFromParent();
  }
}

class SPIRVBackend final : public HostBackend {
public:
  const TargetTraits *traits() const override { return &SPIRVTraits::get(); }

  bool isCodegenInterprocedural() const override { return true; }

  bool isOffload() const override { return true; }

  // One SPIR-V module per compilation; there is no linker to combine splits.
  bool requiresSingleModuleSplit() const override { return true; }

  std::optional<unsigned> sharedMemoryAddressSpace() const override {
    return 3;
  }

  llvm::SimplifyCFGOptions
  adjustSimplifyCFGOptions(llvm::SimplifyCFGOptions options) const override {
    return options.bonusInstThreshold(2);
  }

  void addSanitizers(llvm::ModulePassManager &,
                     const CompilationOptions &) const override {}

  // Kernels run SIMD16, the warp size the MAX plugin reports.
  void attachCodegenAttributes(llvm::Function *kernelEntry) const override {
    kernelEntry->addFnAttr(llvm::Attribute::NoRecurse);
    llvm::LLVMContext &ctx = kernelEntry->getContext();
    kernelEntry->setMetadata(
        "intel_reqd_sub_group_size",
        llvm::MDNode::get(ctx, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(
                                   llvm::Type::getInt32Ty(ctx), 16))));
  }

  // The arch names the device for the driver; LLVM's SPIR-V backend has no
  // processors.
  CompilationOptions
  adjustOptionsForTargetMachine(const CompilationOptions &options,
                                llvm::StringRef moduleTriple) const override {
    CompilationOptions adjusted = options;
    adjusted.targetCpu = "";
    return adjusted;
  }

  void finalizeModuleForTarget(llvm::Module &module, llvm::TargetMachine &tm,
                               llvm::StringRef) const override {
    enableIntelExtensions(tm);
    for (llvm::Function &func : module)
      func.removeFnAttr("target-cpu");
  }

  ErrorOr<BufferRef> emitObject(llvm::Module &module,
                                EmitContext &ctx) const override {
    expandVectorSplices(module);
    if (auto path = llvm::sys::Process::GetEnv("MOJO_SPIRV_DUMP_IR")) {
      std::error_code ec;
      llvm::raw_fd_ostream os(*path, ec);
      if (!ec)
        module.print(os, nullptr);
    }
    // Each module's IR as N.ll before codegen, its SPIR-V as N.spv after: a
    // module that crashed llc is the .ll without a .spv.
    static std::atomic<unsigned> counter{0};
    auto dir = llvm::sys::Process::GetEnv("MOJO_SPIRV_DUMP_DIR");
    std::string stem = dir ? *dir + "/" + std::to_string(counter++) : "";
    if (dir) {
      std::error_code ec;
      llvm::raw_fd_ostream os(stem + ".ll", ec);
      if (!ec)
        module.print(os, nullptr);
    }
    WriteableBufferRef codeBuf = WriteableBuffer::get();
    if (ErrorOrSuccess err =
            ctx.runLlc(module, *codeBuf, /*createObjectFile=*/true))
      return Error(Twine(err.getError()) +
                   ", llc failed to codegen LLVM IR to SPIR-V");
    if (dir) {
      std::error_code ec;
      llvm::raw_fd_ostream os(stem + ".spv", ec);
      if (!ec)
        os.write(codeBuf->getBufferStart(), codeBuf->getBufferSize());
    }
    return BufferRef::take(codeBuf.release());
  }

  ErrorOr<BufferRef> createArchive(llvm::MutableArrayRef<BufferRef> objects,
                                   llvm::StringRef moduleName,
                                   EmitContext &ctx) const override {
    if (objects.size() != 1)
      return Error("spirv backend expects a single object to archive");
    return objects[0];
  }

  bool isBaseTarget() const override { return false; }
};


} // namespace
} // namespace M::KGEN

// SPIR-V is an optional LLVM target: libLLVM does not register it.
extern "C" void LLVMInitializeSPIRVTargetInfo();
extern "C" void LLVMInitializeSPIRVTarget();
extern "C" void LLVMInitializeSPIRVTargetMC();
extern "C" void LLVMInitializeSPIRVAsmPrinter();

MODULAR_EXPORT const M::KGEN::TargetBackend *M_KGEN_getTargetBackend() {
  static const M::KGEN::SPIRVBackend backend = [] {
    LLVMInitializeSPIRVTargetInfo();
    LLVMInitializeSPIRVTarget();
    LLVMInitializeSPIRVTargetMC();
    LLVMInitializeSPIRVAsmPrinter();
    return M::KGEN::SPIRVBackend();
  }();
  return &backend;
}
