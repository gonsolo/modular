//===- Lowering.cpp - Enzyme gradient slots and caches in Mojo memory -----===//
//
// What remove-unnecessary-enzyme-ops leaves (inside HLCF regions) becomes POP
// memory: a gradient slot is a stack slot, a cache a malloc'd stack that
// doubles when full and is freed before the derivative returns.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Dialect/Ops.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Support/MDialect/MAttrs.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include <cstdlib>
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;
namespace KGEN = M::KGEN;
namespace POP = M::KGEN::POP;
namespace HLCF = M::HLCF;

namespace {

Value indexConst(OpBuilder &b, Location loc, uint64_t v) {
  auto idx = KGEN::SIMDType::get(b.getContext(), 1,
                                 KGEN::KGENDType(KGEN::KGENDType::index));
  return KGEN::ParamConstantOp::create(b, loc, KGEN::SIMDAttr::get(v, idx));
}

Value toBuiltin(OpBuilder &b, Location loc, Value v) {
  return POP::CastToBuiltinOp::create(b, loc, b.getIndexType(), v);
}

Value stackSlot(OpBuilder &b, Location loc, Type elem) {
  return POP::StackAllocationOp::create(b, loc, KGEN::PointerType::get(elem),
                                        /*count=*/1, TypedAttr(),
                                        /*markedLifetimes=*/false);
}

Value callC(OpBuilder &b, Location loc, StringRef name, Type result,
            ValueRange args) {
  auto call = POP::ExternalCallOp::create(b, loc, result, name, args);
  return result ? call->getResult(0) : Value();
}

/// GPU threads have no heap: a cache is a per-thread array of
/// MOJO_AD_GPU_CACHE (default 256) elements; pushing past it traps.
void lowerFixedCache(enzyme::InitOp init, OpBuilder &b, Type t) {
  Location loc = init.getLoc();
  uint64_t cap = 256;
  if (const char *env = std::getenv("MOJO_AD_GPU_CACHE"))
    cap = std::strtoull(env, nullptr, 10);
  Type idx = KGEN::SIMDType::get(b.getContext(), 1,
                                 KGEN::KGENDType(KGEN::KGENDType::index));
  Value buf = POP::StackAllocationOp::create(b, loc, KGEN::PointerType::get(t),
                                             cap, TypedAttr(), false);
  Value sizeSlot = stackSlot(b, loc, idx);
  POP::StoreOp::create(b, loc, indexConst(b, loc, 0), sizeSlot);
  for (Operation *user : llvm::make_early_inc_range(init->getUsers())) {
    Location uloc = user->getLoc();
    OpBuilder ub(user);
    Value size = POP::LoadOp::create(ub, uloc, sizeSlot);
    if (auto push = dyn_cast<enzyme::PushOp>(user)) {
      Value full = POP::CmpOp::create(ub, uloc, KGEN::CmpPredicate::GE, size,
                                      indexConst(ub, uloc, cap));
      auto check = HLCF::IfOp::create(ub, uloc, TypeRange{}, full);
      for (Region *r : {&check.getThenRegion(), &check.getElseRegion()})
        r->push_back(new Block());
      OpBuilder tb = OpBuilder::atBlockEnd(&check.getThenRegion().front());
      LLVM::Trap::create(tb, uloc);
      HLCF::YieldOp::create(tb, uloc);
      OpBuilder eb = OpBuilder::atBlockEnd(&check.getElseRegion().front());
      HLCF::YieldOp::create(eb, uloc);
      POP::StoreOp::create(ub, uloc, push.getValue(),
                           POP::OffsetOp::create(ub, uloc, buf,
                                                 toBuiltin(ub, uloc, size)));
      POP::StoreOp::create(
          ub, uloc, POP::AddOp::create(ub, uloc, size, indexConst(ub, uloc, 1)),
          sizeSlot);
    } else if (auto pop = dyn_cast<enzyme::PopOp>(user)) {
      Value prev = POP::SubOp::create(ub, uloc, size, indexConst(ub, uloc, 1));
      POP::StoreOp::create(ub, uloc, prev, sizeSlot);
      pop.replaceAllUsesWith(
          POP::LoadOp::create(ub, uloc,
                              POP::OffsetOp::create(ub, uloc, buf,
                                                    toBuiltin(ub, uloc, prev)))
              .getResult());
    }
    user->erase();
  }
  init->erase();
}

struct LowerEnzymeOpsPass
    : public PassWrapper<LowerEnzymeOpsPass,
                         InterfacePass<FunctionOpInterface>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerEnzymeOpsPass)
  StringRef getArgument() const override { return "mojo-lower-enzyme-ops"; }

  void runOnOperation() override {
    FunctionOpInterface fn = getOperation();
    auto target = M::lookupTargetInfo(fn);
    bool gpu = target && (target.isGPU() || target.getTriple().isSPIRV());
    Block &entry = fn.getFunctionBody().front();
    Operation *ret = entry.getTerminator();
    SmallVector<enzyme::InitOp> inits;
    fn.walk([&](enzyme::InitOp init) { inits.push_back(init); });
    for (enzyme::InitOp init : inits) {
      Location loc = init.getLoc();
      OpBuilder b = OpBuilder::atBlockBegin(&entry);
      if (auto grad = dyn_cast<enzyme::GradientType>(init.getType())) {
        Type t = grad.getBasetype();
        Value slot = stackSlot(b, loc, t);
        if (auto iface = dyn_cast<enzyme::AutoDiffTypeInterface>(t))
          if (!iface.isMutable())
            POP::StoreOp::create(b, loc, iface.createNullValue(b, loc), slot);
        for (Operation *user : llvm::make_early_inc_range(init->getUsers())) {
          OpBuilder ub(user);
          if (auto get = dyn_cast<enzyme::GetOp>(user)) {
            get.replaceAllUsesWith(
                POP::LoadOp::create(ub, user->getLoc(), slot).getResult());
          } else if (auto set = dyn_cast<enzyme::SetOp>(user)) {
            POP::StoreOp::create(ub, user->getLoc(), set.getValue(), slot);
          } else {
            user->emitError("unexpected use of an enzyme gradient");
            return signalPassFailure();
          }
          user->erase();
        }
        init->erase();
        continue;
      }
      auto cache = dyn_cast<enzyme::CacheType>(init.getType());
      if (!cache) {
        init->emitError("unexpected enzyme.init type");
        return signalPassFailure();
      }
      Type t = cache.getType();
      Type ptrT = KGEN::PointerType::get(t);
      Type idx = KGEN::SIMDType::get(b.getContext(), 1,
                                     KGEN::KGENDType(KGEN::KGENDType::index));
      Type raw = KGEN::PointerType::get(b.getNoneType());
      if (gpu) {
        lowerFixedCache(init, b, t);
        continue;
      }
      Value bufSlot = stackSlot(b, loc, ptrT);
      Value sizeSlot = stackSlot(b, loc, idx);
      Value capSlot = stackSlot(b, loc, idx);
      Value initialBytes = indexConst(b, loc, 1024);
      Value base = POP::PointerBitcastOp::create(
          b, loc, ptrT, callC(b, loc, "malloc", raw, {initialBytes}));
      // pop.offset scales by the element size; measure it once.
      Value one = toBuiltin(b, loc, indexConst(b, loc, 1));
      Value bytes = index::SubOp::create(
          b, loc,
          POP::PointerToIndexOp::create(
              b, loc, POP::OffsetOp::create(b, loc, base, one)),
          POP::PointerToIndexOp::create(b, loc, base));
      Value elemSize = POP::CastFromBuiltinOp::create(b, loc, idx, bytes);
      POP::StoreOp::create(b, loc, base, bufSlot);
      POP::StoreOp::create(b, loc, indexConst(b, loc, 0), sizeSlot);
      POP::StoreOp::create(b, loc, initialBytes, capSlot);

      for (Operation *user : llvm::make_early_inc_range(init->getUsers())) {
        Location uloc = user->getLoc();
        OpBuilder ub(user);
        Value size = POP::LoadOp::create(ub, uloc, sizeSlot);
        if (auto push = dyn_cast<enzyme::PushOp>(user)) {
          Value one = indexConst(ub, uloc, 1);
          Value next = POP::AddOp::create(ub, uloc, size, one);
          Value need = POP::MulOp::create(ub, uloc, next, elemSize);
          Value cap = POP::LoadOp::create(ub, uloc, capSlot);
          Value full =
              POP::CmpOp::create(ub, uloc, KGEN::CmpPredicate::GT, need, cap);
          auto grow = HLCF::IfOp::create(ub, uloc, TypeRange{}, full);
          for (Region *r : {&grow.getThenRegion(), &grow.getElseRegion()})
            r->push_back(new Block());
          {
            OpBuilder gb = OpBuilder::atBlockEnd(&grow.getThenRegion().front());
            Value doubled = POP::AddOp::create(gb, uloc, cap, cap);
            Value old = POP::PointerBitcastOp::create(
                gb, uloc, raw, POP::LoadOp::create(gb, uloc, bufSlot));
            Value fresh = callC(gb, uloc, "realloc", raw, {old, doubled});
            POP::StoreOp::create(
                gb, uloc, POP::PointerBitcastOp::create(gb, uloc, ptrT, fresh),
                bufSlot);
            POP::StoreOp::create(gb, uloc, doubled, capSlot);
            HLCF::YieldOp::create(gb, uloc);
            OpBuilder eb = OpBuilder::atBlockEnd(&grow.getElseRegion().front());
            HLCF::YieldOp::create(eb, uloc);
          }
          Value buf = POP::LoadOp::create(ub, uloc, bufSlot);
          POP::StoreOp::create(ub, uloc, push.getValue(),
                               POP::OffsetOp::create(ub, uloc, buf, toBuiltin(ub, uloc, size)));
          POP::StoreOp::create(ub, uloc, next, sizeSlot);
        } else if (auto pop = dyn_cast<enzyme::PopOp>(user)) {
          Value prev =
              POP::SubOp::create(ub, uloc, size, indexConst(ub, uloc, 1));
          POP::StoreOp::create(ub, uloc, prev, sizeSlot);
          Value buf = POP::LoadOp::create(ub, uloc, bufSlot);
          pop.replaceAllUsesWith(
              POP::LoadOp::create(ub, uloc,
                                  POP::OffsetOp::create(ub, uloc, buf, toBuiltin(ub, uloc, prev)))
                  .getResult());
        } else {
          user->emitError("unexpected use of an enzyme cache");
          return signalPassFailure();
        }
        user->erase();
      }
      init->erase();
      OpBuilder fb(ret);
      callC(fb, loc, "free", Type(),
            {POP::PointerBitcastOp::create(
                fb, loc, raw, POP::LoadOp::create(fb, loc, bufSlot))});
    }
  }
};

} // namespace

void M::Autodiff::registerLoweringPasses() {
  PassRegistration<LowerEnzymeOpsPass>();
}
