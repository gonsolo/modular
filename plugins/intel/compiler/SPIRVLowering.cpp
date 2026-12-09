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
// MLIR-lowering policy for SPIR-V (Intel GPU) targets.
//
//===----------------------------------------------------------------------===//

#include "Target/TargetLowering.h"
#include "Support/SymbolExport.h"
#include "SPIRVTraits.h"

#include "KGENToLLVM/Target/max_license/GPUCommon.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/DenseMap.h"

using namespace mlir;

namespace M::KGEN {
namespace {

constexpr unsigned kFunctionAS = 0;
constexpr unsigned kCrossWorkgroupAS = 1;
constexpr unsigned kGenericAS = 4;

/// Work-group and sub-group collectives: external calls nothing else marks convergent.
static bool isConvergentBuiltin(StringRef name) {
  if (name.consume_front("_Z")) {
    unsigned len;
    if (name.consumeInteger(10, len) || len > name.size())
      return false;
    name = name.take_front(len);
  }
  return name == "barrier" || name.starts_with("work_group_") ||
         name.starts_with("sub_group_") ||
         name.starts_with("intel_sub_group_") ||
         name.starts_with("__spirv_ControlBarrier") ||
         name.starts_with("__spirv_Group") ||
         name.starts_with("__spirv_Subgroup");
}

/// Renumbers Mojo's (NVVM) address spaces to SPIR-V's and gives kernels the
/// OpenCL ABI: pointer arguments in CrossWorkgroup (byval ones in Function)
/// and module globals in CrossWorkgroup instead of the generic space.
struct SPIRVAddressSpacePass
    : public PassWrapper<SPIRVAddressSpacePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SPIRVAddressSpacePass)

  StringRef getArgument() const final { return "kgen-spirv-address-spaces"; }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    llvm::DenseMap<StringAttr, unsigned> globalSpaces;
    module.walk([&](LLVM::GlobalOp global) {
      unsigned as = global.getAddrSpace();
      globalSpaces[global.getSymNameAttr()] = as;
      global.setAddrSpace(as == 0 ? kCrossWorkgroupAS
                                  : mojoToSPIRVAddressSpace(as));
    });

    AttrTypeReplacer replacer;
    replacer.addReplacement([&](LLVM::LLVMPointerType type) -> Type {
      return LLVM::LLVMPointerType::get(
          ctx, mojoToSPIRVAddressSpace(type.getAddressSpace()));
    });
    replacer.recursivelyReplaceElementsIn(module, /*replaceAttrs=*/true,
                                          /*replaceLocs=*/false,
                                          /*replaceTypes=*/true);

    auto generic = LLVM::LLVMPointerType::get(ctx, kGenericAS);
    module.walk([&](LLVM::AllocaOp alloca) {
      if (alloca.getType().getAddressSpace() != kGenericAS)
        return;
      alloca.getResult().setType(LLVM::LLVMPointerType::get(ctx, kFunctionAS));
      OpBuilder b(alloca->getBlock(), std::next(alloca->getIterator()));
      auto cast = LLVM::AddrSpaceCastOp::create(b, alloca.getLoc(), generic,
                                                alloca.getResult());
      alloca.getResult().replaceUsesWithIf(cast, [&](OpOperand &use) {
        Operation *user = use.getOwner();
        return user != cast && !isa<LLVM::LifetimeStartOp, LLVM::LifetimeEndOp>(user);
      });
    });
    module.walk([&](LLVM::AddressOfOp addr) {
      auto it = globalSpaces.find(addr.getGlobalNameAttr().getAttr());
      if (it == globalSpaces.end() || it->second != 0)
        return;
      addr.getResult().setType(
          LLVM::LLVMPointerType::get(ctx, kCrossWorkgroupAS));
      OpBuilder b(addr->getBlock(), std::next(addr->getIterator()));
      auto cast = LLVM::AddrSpaceCastOp::create(b, addr.getLoc(), generic,
                                                addr.getResult());
      addr.getResult().replaceAllUsesExcept(cast, cast);
    });

    module.walk([&](LLVM::LLVMFuncOp func) {
      func->removeAttr("kgen.spirv.max_work_group_size");
      if (func.isExternal() && isConvergentBuiltin(func.getSymName()))
        func.setConvergent(true);
      if (func.getCConv() != LLVM::cconv::CConv::SPIR_KERNEL || func.isExternal())
        return;
      Block &entry = func.getBody().front();
      OpBuilder b(&entry, entry.begin());
      SmallVector<Type> params(func.getFunctionType().getParams());
      for (auto [i, arg] : llvm::enumerate(entry.getArguments())) {
        auto ptr = dyn_cast<LLVM::LLVMPointerType>(arg.getType());
        if (!ptr || ptr.getAddressSpace() != kGenericAS)
          continue;
        bool byVal = static_cast<bool>(
            func.getArgAttr(i, LLVM::LLVMDialect::getByValAttrName()));
        auto argType = LLVM::LLVMPointerType::get(
            ctx, byVal ? kFunctionAS : kCrossWorkgroupAS);
        arg.setType(argType);
        params[i] = argType;
        auto cast = LLVM::AddrSpaceCastOp::create(b, func.getLoc(), generic, arg);
        arg.replaceAllUsesExcept(cast, cast);
      }
      func.setFunctionType(LLVM::LLVMFunctionType::get(
          func.getFunctionType().getReturnType(), params,
          func.getFunctionType().isVarArg()));
    });
  }
};

class SPIRVLowering final : public TargetLowering {
public:
  const TargetTraits *traits() const override { return &SPIRVTraits::get(); }

  mlir::Type lowerKernelArgToMemory(mlir::Type type) const override {
    return lowerAggregateArgToMemory(type);
  }

  bool needsVerification() const override { return true; }

  mlir::LogicalResult verifyOp(mlir::Operation *op) const override {
    return verifyNoGPUHeapAllocation(op);
  }

  bool isConvergentOp(mlir::Operation *op) const override {
    // By name: the plugin's copy of the POP dialect has its own TypeIDs.
    if (op->getName().getStringRef() != "pop.external_call")
      return false;
    auto callee = op->getAttrOfType<StringAttr>("func");
    return callee && isConvergentBuiltin(callee.getValue());
  }

  void addPostLowerToLLVMPasses(mlir::OpPassManager &pm) const override {
    pm.addPass(std::make_unique<SPIRVAddressSpacePass>());
  }

  void markExportedKernel(mlir::Operation *func) const override {
    cast<LLVM::LLVMFuncOp>(func).setCConv(LLVM::cconv::CConv::SPIR_KERNEL);
  }

  bool isExportedKernel(mlir::Operation *func) const override {
    auto llvmFunc = dyn_cast<LLVM::LLVMFuncOp>(func);
    return llvmFunc && llvmFunc.getCConv() == LLVM::cconv::CConv::SPIR_KERNEL;
  }

  llvm::StringRef getKernelByValArgAttrName() const override {
    return mlir::LLVM::LLVMDialect::getByValAttrName();
  }

  bool isBaseTarget() const override { return false; }
};


} // namespace
} // namespace M::KGEN

MODULAR_EXPORT const M::KGEN::TargetLowering *M_KGEN_getTargetLowering() {
  static const M::KGEN::SPIRVLowering lowering;
  return &lowering;
}
