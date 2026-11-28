//===- Memory.cpp - Enzyme-MLIR memory and call interfaces for Mojo -------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "Interfaces/Utils.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/POPDialect/POPDialect.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/POPDialect/POPTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/CallInterfaces.h"

using namespace mlir;
using namespace mlir::enzyme;
namespace KGEN = M::KGEN;
namespace POP = M::KGEN::POP;

namespace edetail = mlir::enzyme::detail;

namespace {

constexpr llvm::StringLiteral kVjpAttr = "mojo.vjp";

/// Pointers and arrays of pointers: the shadow is memory of the same shape.
template <typename T>
struct MutableTypeInterface
    : public AutoDiffTypeInterface::ExternalModel<MutableTypeInterface<T>, T> {
  Attribute createNullAttr(Type) const { return nullptr; }
  Value createNullValue(Type self, OpBuilder &b, Location loc) const {
    emitError(loc) << "no null value for " << self;
    return nullptr;
  }
  Value createAddOp(Type, OpBuilder &, Location, Value, Value) const {
    llvm_unreachable("shadow memory is not added");
  }
  Value createConjOp(Type, OpBuilder &, Location, Value x) const { return x; }
  Type getShadowType(Type self, int64_t width) const {
    assert(width == 1 && "batched Mojo derivatives are not supported");
    return self;
  }
  bool isMutable(Type) const { return true; }
  LogicalResult zeroInPlace(Type, OpBuilder &, Location, Value) const {
    return failure();
  }
  bool isZero(Type, Value) const { return false; }
  bool isZeroAttr(Type, Attribute) const { return false; }
  int64_t getApproxSize(Type) const { return 64; }
};

Value shadowOf(Operation *op, MGradientUtilsReverse *gutils, Value v,
               OpBuilder &b) {
  if (!gutils->isConstantValue(v))
    return gutils->invertPointerM(v, b);
  if (isa<AutoDiffTypeInterface>(v.getType()))
    return oputils::inactiveStoredValueShadow(op, *gutils, v, b);
  return gutils->getNewFromOriginal(v);
}

/// Ops that only move pointers (offset, bitcast, gep, array building): the
/// shadow is the same op on the shadow operands, the adjoint is empty.
template <typename OpTy>
struct PointerIdentityReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<
          PointerIdentityReverse<OpTy>, OpTy> {
  LogicalResult createReverseModeAdjoint(Operation *, OpBuilder &,
                                         MGradientUtilsReverse *,
                                         SmallVector<Value>) const {
    return success();
  }
  SmallVector<Value> cacheValues(Operation *, MGradientUtilsReverse *) const {
    return {};
  }
  LogicalResult createShadowValues(Operation *op, OpBuilder &b,
                                   MGradientUtilsReverse *gutils) const {
    if (llvm::all_of(op->getResults(),
                     [&](Value r) { return gutils->isConstantValue(r); }))
      return success();
    Operation *shadow = b.clone(*gutils->getNewFromOriginal(op));
    for (OpOperand &operand : op->getOpOperands())
      if (isa<AutoDiffTypeInterface>(operand.get().getType()) &&
          cast<AutoDiffTypeInterface>(operand.get().getType()).isMutable())
        shadow->setOperand(operand.getOperandNumber(),
                           shadowOf(op, gutils, operand.get(), b));
    for (auto [res, sres] : llvm::zip(op->getResults(), shadow->getResults()))
      if (!gutils->isConstantValue(res))
        gutils->setInvertedPointer(res, sres);
    return success();
  }
};

/// d(shadow[ptr]) += d(load): the adjoint of reading active memory.
struct LoadOpReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<LoadOpReverse,
                                                       POP::LoadOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto load = cast<POP::LoadOp>(op);
    auto iface = dyn_cast<AutoDiffTypeInterface>(load.getType());
    if (!iface || iface.isMutable() || gutils->isConstantValue(load) ||
        gutils->isConstantValue(load.getPtr()))
      return success();
    Value grad = gutils->diffe(load, b);
    Value shadowPtr = gutils->popCache(caches.front(), b);
    if (gutils->AtomicAdd) {
      POP::AtomicRMWOp::create(b, load.getLoc(), grad.getType(),
                               POP::AtomicBinOp::ADD, shadowPtr, grad,
                               POP::AtomicOrdering::MONOTONIC, StringAttr());
      return success();
    }
    Value old = POP::LoadOp::create(b, load.getLoc(), shadowPtr);
    POP::StoreOp::create(b, load.getLoc(),
                         iface.createAddOp(b, load.getLoc(), old, grad),
                         shadowPtr);
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    auto load = cast<POP::LoadOp>(op);
    auto iface = dyn_cast<AutoDiffTypeInterface>(load.getType());
    if (!iface || iface.isMutable() || gutils->isConstantValue(load) ||
        gutils->isConstantValue(load.getPtr()))
      return {};
    OpBuilder cb(gutils->getNewFromOriginal(op));
    return {gutils->initAndPushCache(
        gutils->invertPointerM(load.getPtr(), cb), cb)};
  }
  LogicalResult createShadowValues(Operation *op, OpBuilder &b,
                                   MGradientUtilsReverse *gutils) const {
    auto load = cast<POP::LoadOp>(op);
    auto iface = dyn_cast<AutoDiffTypeInterface>(load.getType());
    if (!iface || !iface.isMutable() || gutils->isConstantValue(load))
      return success();
    if (gutils->isConstantValue(load.getPtr()))
      return op->emitError("active pointer loaded from inactive memory");
    auto shadow = cast<POP::LoadOp>(b.clone(*gutils->getNewFromOriginal(op)));
    shadow.getPtrMutable().assign(gutils->invertPointerM(load.getPtr(), b));
    gutils->setInvertedPointer(load, shadow);
    return success();
  }
};

/// d(val) += shadow[ptr]; shadow[ptr] = 0. Stored pointers get their shadow
/// stored into shadow memory instead.
struct StoreOpReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<StoreOpReverse,
                                                       POP::StoreOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto store = cast<POP::StoreOp>(op);
    Value val = store.getArg();
    auto iface = dyn_cast<AutoDiffTypeInterface>(val.getType());
    if (!iface || iface.isMutable() || gutils->isConstantValue(store.getPtr()))
      return success();
    Value shadowPtr = gutils->popCache(caches.front(), b);
    if (!gutils->isConstantValue(val))
      gutils->addToDiffe(
          val, POP::LoadOp::create(b, store.getLoc(), shadowPtr), b);
    POP::StoreOp::create(b, store.getLoc(),
                         iface.createNullValue(b, store.getLoc()), shadowPtr);
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    auto store = cast<POP::StoreOp>(op);
    auto iface = dyn_cast<AutoDiffTypeInterface>(store.getArg().getType());
    if (!iface || iface.isMutable() || gutils->isConstantValue(store.getPtr()))
      return {};
    OpBuilder cb(gutils->getNewFromOriginal(op));
    return {gutils->initAndPushCache(
        gutils->invertPointerM(store.getPtr(), cb), cb)};
  }
  LogicalResult createShadowValues(Operation *op, OpBuilder &b,
                                   MGradientUtilsReverse *gutils) const {
    auto store = cast<POP::StoreOp>(op);
    auto iface = dyn_cast<AutoDiffTypeInterface>(store.getArg().getType());
    if (!iface || !iface.isMutable() || gutils->isConstantValue(store.getPtr()))
      return success();
    auto shadow =
        cast<POP::StoreOp>(b.clone(*gutils->getNewFromOriginal(op)));
    shadow.getArgMutable().assign(shadowOf(op, gutils, store.getArg(), b));
    shadow.getPtrMutable().assign(gutils->invertPointerM(store.getPtr(), b));
    return success();
  }
};

/// kgen.call implements only KGEN's own call interface.
struct CallArgAttrsModel
    : public ArgAndResultAttrsOpInterface::ExternalModel<CallArgAttrsModel,
                                                         KGEN::CallOp> {
  ArrayAttr getArgAttrsAttr(Operation *) const { return nullptr; }
  ArrayAttr getResAttrsAttr(Operation *) const { return nullptr; }
  void setArgAttrsAttr(Operation *, ArrayAttr) const {}
  void setResAttrsAttr(Operation *, ArrayAttr) const {}
  Attribute removeArgAttrsAttr(Operation *) const { return nullptr; }
  Attribute removeResAttrsAttr(Operation *) const { return nullptr; }
};

struct CallOpInterfaceModel
    : public CallOpInterface::ExternalModel<CallOpInterfaceModel,
                                            KGEN::CallOp> {
  CallInterfaceCallable getCallableForCallee(Operation *op) const {
    return cast<KGEN::CallOp>(op).getCalleeSymbol();
  }
  void setCalleeFromCallable(Operation *op,
                             CallInterfaceCallable callee) const {
    auto call = cast<KGEN::CallOp>(op);
    call.setCalleeAttr(KGEN::SymbolConstantAttr::get(
        cast<FlatSymbolRefAttr>(cast<SymbolRefAttr>(callee)),
        call.getCalleeType()));
  }
  Operation::operand_range getArgOperands(Operation *op) const {
    return op->getOperands();
  }
  MutableOperandRange getArgOperandsMutable(Operation *op) const {
    return MutableOperandRange(op);
  }
  Operation *resolveCallableInTable(Operation *op,
                                    SymbolTableCollection *table) const {
    return table->lookupNearestSymbolFrom(
        op, cast<KGEN::CallOp>(op).getCalleeSymbol());
  }
  Operation *resolveCallable(Operation *op) const {
    return SymbolTable::lookupNearestSymbolFrom(
        op, cast<KGEN::CallOp>(op).getCalleeSymbol());
  }
};

/// A call made through std.autodiff.with_vjp carries `mojo.vjp`: its adjoint
/// is a call of that function on (args, shadows, dret); other calls use
/// Enzyme's generic rule.
struct CallOpReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<CallOpReverse,
                                                       KGEN::CallOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto vjp = op->getAttrOfType<FlatSymbolRefAttr>(kVjpAttr);
    if (!vjp)
      return edetail::callReverseHandler(op, b, gutils, caches);
    auto fn = SymbolTable::lookupNearestSymbolFrom<KGEN::FuncOp>(op, vjp);
    if (!fn)
      return op->emitError("missing vjp function ") << vjp;
    SmallVector<Value> args;
    unsigned c = 0;
    Value activeFloat;
    for (Value operand : op->getOperands()) {
      args.push_back(gutils->popCache(caches[c++], b));
      auto iface = dyn_cast<AutoDiffTypeInterface>(operand.getType());
      if (iface && iface.isMutable())
        args.push_back(gutils->popCache(caches[c++], b));
      else if (!activeFloat && iface && !gutils->isConstantValue(operand))
        activeFloat = operand;
    }
    for (Value res : op->getResults())
      if (auto iface = dyn_cast<AutoDiffTypeInterface>(res.getType()))
        if (!iface.isMutable())
          args.push_back(gutils->isConstantValue(res)
                             ? iface.createNullValue(b, op->getLoc())
                             : gutils->diffe(res, b));
    if (args.size() != fn.getNumArguments())
      return op->emitError("vjp ") << vjp << " takes "
                                   << fn.getNumArguments() << " arguments, "
                                   << "the call provides " << args.size();
    auto call = KGEN::CallOp::create(b, op->getLoc(),
                                     KGEN::SymbolConstantAttr::get(fn), args);
    if (activeFloat && call->getNumResults() == 1)
      gutils->addToDiffe(activeFloat, call->getResult(0), b);
    for (Value res : op->getResults())
      if (isa<AutoDiffTypeInterface>(res.getType()) &&
          !gutils->isConstantValue(res) &&
          !cast<AutoDiffTypeInterface>(res.getType()).isMutable())
        gutils->zeroDiffe(res, b);
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    if (!op->hasAttr(kVjpAttr))
      return edetail::callCacheValues(op, gutils);
    OpBuilder cb(gutils->getNewFromOriginal(op));
    SmallVector<Value> caches;
    for (Value operand : op->getOperands()) {
      caches.push_back(
          gutils->initAndPushCache(gutils->getNewFromOriginal(operand), cb));
      auto iface = dyn_cast<AutoDiffTypeInterface>(operand.getType());
      if (iface && iface.isMutable())
        caches.push_back(gutils->initAndPushCache(
            shadowOf(op, gutils, operand, cb), cb));
    }
    return caches;
  }
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
};

} // namespace

void M::Autodiff::registerMemoryInterfaces(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, KGEN::KGENDialect *) {
    KGEN::PointerType::attachInterface<MutableTypeInterface<KGEN::PointerType>>(
        *ctx);
    KGEN::CallOp::attachInterface<CallArgAttrsModel>(*ctx);
    KGEN::CallOp::attachInterface<CallOpInterfaceModel>(*ctx);
    KGEN::CallOp::attachInterface<AutoDiffCallFwd<KGEN::CallOp>>(*ctx);
    KGEN::CallOp::attachInterface<CallOpReverse>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, POP::POPDialect *) {
    POP::ArrayType::attachInterface<MutableTypeInterface<POP::ArrayType>>(*ctx);
    POP::LoadOp::attachInterface<LoadOpReverse>(*ctx);
    POP::StoreOp::attachInterface<StoreOpReverse>(*ctx);
    POP::OffsetOp::attachInterface<PointerIdentityReverse<POP::OffsetOp>>(*ctx);
    POP::PointerBitcastOp::attachInterface<
        PointerIdentityReverse<POP::PointerBitcastOp>>(*ctx);
    POP::ArrayGEPOp::attachInterface<PointerIdentityReverse<POP::ArrayGEPOp>>(
        *ctx);
    POP::ArrayCreateOp::attachInterface<
        PointerIdentityReverse<POP::ArrayCreateOp>>(*ctx);
    POP::ArrayGetOp::attachInterface<PointerIdentityReverse<POP::ArrayGetOp>>(
        *ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, KGEN::KGENDialect *) {
    KGEN::StructGEPOp::attachInterface<PointerIdentityReverse<KGEN::StructGEPOp>>(
        *ctx);
  });
}
