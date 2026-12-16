//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// LLVM codegen policy for SPIR-V. Reuses the host `llc` path (HostBackend)
// with LLVM's in-tree SPIR-V backend, whose object output is already the
// binary module the OpenCL runtimes load, so nothing is linked. The host builds
// the TargetMachine, because it owns the LLVM target registry. The host's
// PluginBackend dispatcher obtains this object through
// `M_KGEN_getTargetBackend`.
//
//===----------------------------------------------------------------------===//

#include "KGEN/Compiler/Compiler.h"
#include "LLVM/Transforms/SPIRVAddressSpacePass.h"

#include "Mojo/Compiler/Target/TargetBackend.h"
#include "SPIRVCommandLine.h"
#include "SPIRVInit.h"
#include "SPIRVSubtarget.h"
#include "SPIRVTargetMachine.h"
#include "Target/Host/HostBackend.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/TargetParser/Triple.h"

namespace M::KGEN {
namespace {

/// The SPIR-V extensions Intel's driver supports. LLVM's SPIR-V backend reads
/// `-spirv-ext` from the target machine's library options, which the host does
/// not fill, so they are set on the subtarget directly.
void enableIntelExtensions(llvm::TargetMachine &tm) {
  static const llvm::ExtensionSet extensions = [] {
    const char *names = "+SPV_EXT_shader_atomic_float_add,"
                        "+SPV_EXT_shader_atomic_float_min_max,"
                        "+SPV_INTEL_subgroups,"
                        "+SPV_INTEL_masked_gather_scatter,"
                        "+SPV_EXT_relaxed_printf_string_address_space";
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


/// Whether `entry` or a function it calls uses sub-group builtins or ray queries.
bool usesSubgroups(llvm::Function &entry) {
  llvm::SmallPtrSet<llvm::Function *, 32> seen{&entry};
  llvm::SmallVector<llvm::Function *> work{&entry};
  while (!work.empty())
    for (llvm::Instruction &inst : llvm::instructions(*work.pop_back_val()))
      if (auto *call = llvm::dyn_cast<llvm::CallBase>(&inst))
        if (llvm::Function *callee = call->getCalledFunction()) {
          if (callee->getName().contains("sub_group") ||
              callee->getName().starts_with("intel_"))
            return true;
          if (seen.insert(callee).second)
            work.push_back(callee);
        }
  return false;
}

class OpenCLBackend final : public HostBackend {
public:
  const TargetTraits *traits() const override {
    return M_KGEN_getTargetTraits();
  }

  bool isOffload() const override { return true; }

  // The SPIR-V object is the artifact `bundle_load` takes, so it is returned
  // as `llc` wrote it rather than linked into a shared object.
  ErrorOr<BufferRef> emitObject(llvm::Module &module,
                                EmitContext &ctx) const override {
    expandVectorSplices(module);
    WriteableBufferRef codeBuf = WriteableBuffer::get();
    if (ErrorOrSuccess error =
            ctx.runLlc(module, *codeBuf, /*createObjectFile=*/true)) {
      return Error(Twine(error.getError()) +
                   ", llc failed to codegen LLVM IR to SPIR-V");
    }
    return BufferRef::take(codeBuf.release());
  }

  // The `#kgen.target` arch (`pocl-cpu`, `bmg-g21`) names an OpenCL device,
  // not an LLVM SPIR-V processor, which has none. Passed on, it makes LLVM
  // warn on every compile and builds one subtarget per function.
  CompilationOptions
  adjustOptionsForTargetMachine(const CompilationOptions &options,
                                llvm::StringRef) const override {
    CompilationOptions adjusted = options;
    adjusted.targetCpu = "";
    return adjusted;
  }

  // The MAX hooks report a warp size of 16, so a kernel that can observe the
  // width gets that one unless it names its own.
  void attachCodegenAttributes(llvm::Function *kernelEntry) const override {
    if (kernelEntry->getMetadata("intel_reqd_sub_group_size") ||
        !usesSubgroups(*kernelEntry))
      return;
    llvm::LLVMContext &ctx = kernelEntry->getContext();
    kernelEntry->setMetadata(
        "intel_reqd_sub_group_size",
        llvm::MDNode::get(ctx, llvm::ConstantAsMetadata::get(
                                   llvm::ConstantInt::get(
                                       llvm::Type::getInt32Ty(ctx), 16))));
  }

  void finalizeModuleForTarget(llvm::Module &module, llvm::TargetMachine &tm,
                               llvm::StringRef) const override {
    enableIntelExtensions(tm);
    // The features string names the host-side target's features, which the
    // SPIR-V backend does not know either.
    for (llvm::Function &fn : module) {
      fn.removeFnAttr("target-cpu");
      fn.removeFnAttr("target-features");
    }
  }

  // Runs before every other pass at every optimization level, while each
  // address-space-0 pointer that is not an `alloca` is still generic by
  // construction (docs/spirv-address-spaces.md, "Where the pass runs").
  void addPipelineStartPasses(llvm::ModulePassManager &mpm,
                              const CompilationOptions &) const override {
    mpm.addPass(SPIRVAddressSpacePass());
  }

  void registerPipelinePasses(llvm::PassBuilder &passBuilder) const override {
    passBuilder.registerPipelineParsingCallback(
        [](llvm::StringRef name, llvm::ModulePassManager &mpm,
           llvm::ArrayRef<llvm::PassBuilder::PipelineElement>) -> bool {
          if (name == "kgen-spirv-addrspace") {
            mpm.addPass(SPIRVAddressSpacePass());
            return true;
          }
          return false;
        });
  }

protected:
  std::optional<unsigned> sharedMemoryAddressSpace() const override {
    return 3; // SPIR-V Workgroup
  }

  bool isBaseTarget() const override { return false; }
};

} // namespace
} // namespace M::KGEN

const M::KGEN::TargetBackend *M_KGEN_getTargetBackend() {
  if (!M::KGEN::ensureSPIRVInitialized())
    return nullptr;
  static const M::KGEN::OpenCLBackend instance;
  return &instance;
}
