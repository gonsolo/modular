//===- Interfaces.cpp - Enzyme-MLIR interfaces for Mojo dialects ----------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "Mojo/HLCFDialect/HLCFDialect.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/POPDialect/POPDialect.h"
#include "Mojo/POPDialect/POPOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Matchers.h"

using namespace mlir;
using namespace mlir::enzyme;
namespace KGEN = M::KGEN;
namespace POP = M::KGEN::POP;
namespace HLCF = M::HLCF;

namespace {

bool isFloat(Type type) {
  auto simd = dyn_cast<KGEN::SIMDType>(type);
  if (!simd)
    return false;
  auto dtype = simd.getResolvedDType();
  return dtype && dtype->isFloat();
}

struct SIMDTypeInterface
    : public AutoDiffTypeInterface::ExternalModel<SIMDTypeInterface,
                                                  KGEN::SIMDType> {
  Attribute createNullAttr(Type self) const {
    return KGEN::SIMDAttr::getZeroValue(cast<KGEN::SIMDType>(self));
  }
  Value createNullValue(Type self, OpBuilder &b, Location loc) const {
    if (auto zero = dyn_cast_if_present<TypedAttr>(createNullAttr(self)))
      return KGEN::ParamConstantOp::create(b, loc, zero);
    return KGEN::ParamConstantOp::create(b, loc, M::UninitMemAttr::get(self));
  }
  Value createAddOp(Type, OpBuilder &b, Location loc, Value x, Value y) const {
    return POP::AddOp::create(b, loc, x, y);
  }
  Value createConjOp(Type, OpBuilder &, Location, Value x) const { return x; }
  Type getShadowType(Type self, int64_t width) const {
    assert(width == 1 && "batched Mojo derivatives are not supported");
    return self;
  }
  bool isMutable(Type) const { return false; }
  LogicalResult zeroInPlace(Type, OpBuilder &, Location, Value) const {
    return failure();
  }
  bool isZeroAttr(Type self, Attribute attr) const {
    return attr == createNullAttr(self);
  }
  bool isZero(Type self, Value val) const {
    Attribute attr;
    return matchPattern(val, m_Constant(&attr)) && isZeroAttr(self, attr);
  }
  int64_t getApproxSize(Type self) const {
    auto simd = cast<KGEN::SIMDType>(self);
    auto size = simd.getResolvedSize();
    return 64 * (size ? *size : 1);
  }
};

// Integer and index arithmetic shares ops with float arithmetic.
template <typename OpTy>
struct FloatOnlyActivity
    : public ActivityOpInterface::ExternalModel<FloatOnlyActivity<OpTy>, OpTy> {
  bool isInactive(Operation *op) const {
    return !isFloat(op->getResult(0).getType());
  }
  bool isArgInactive(Operation *op, size_t) const { return isInactive(op); }
};

/// Inactive unless the result is a float; operand `skip` (a condition or an
/// index) and non-float operands never carry a gradient.
template <typename OpTy, int skip>
struct FloatDataActivity
    : public ActivityOpInterface::ExternalModel<FloatDataActivity<OpTy, skip>,
                                                OpTy> {
  bool isInactive(Operation *op) const {
    return !isFloat(op->getResult(0).getType());
  }
  bool isArgInactive(Operation *op, size_t idx) const {
    return int(idx) == skip || isInactive(op) ||
           !isFloat(op->getOperand(idx).getType());
  }
};

/// Float-to-float casts pass the gradient back through the reverse cast.
struct CastReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<CastReverse, POP::CastOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value>) const {
    Value res = op->getResult(0);
    if (gutils->isConstantValue(res))
      return success();
    Value g = gutils->diffe(res, b);
    gutils->zeroDiffe(res, b);
    Value in = op->getOperand(0);
    if (isFloat(in.getType()) && !gutils->isConstantValue(in))
      gutils->addToDiffe(in, POP::CastOp::create(b, op->getLoc(), in.getType(), g), b);
    return success();
  }
  SmallVector<Value> cacheValues(Operation *, MGradientUtilsReverse *) const {
    return {};
  }
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
};

struct SelectActivity
    : public ActivityOpInterface::ExternalModel<SelectActivity,
                                                POP::SelectOp> {
  bool isInactive(Operation *op) const {
    return !isFloat(op->getResult(0).getType());
  }
  bool isArgInactive(Operation *op, size_t idx) const {
    return idx == 0 || isInactive(op);
  }
};

/// max/min pass the gradient to the operand they selected.
template <typename OpTy, bool isMax>
struct MinMaxReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<MinMaxReverse<OpTy, isMax>,
                                                       OpTy> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    Value res = op->getResult(0);
    if (gutils->isConstantValue(res))
      return success();
    Location loc = op->getLoc();
    Value x = gutils->popCache(caches[0], b);
    Value y = gutils->popCache(caches[1], b);
    Value g = gutils->diffe(res, b);
    gutils->zeroDiffe(res, b);
    Value takeX = POP::CmpOp::create(
        b, loc, isMax ? KGEN::CmpPredicate::GE : KGEN::CmpPredicate::LE, x, y);
    Value zero = cast<AutoDiffTypeInterface>(res.getType()).createNullValue(b, loc);
    if (!gutils->isConstantValue(op->getOperand(0)))
      gutils->addToDiffe(op->getOperand(0),
                         POP::SIMDSelectOp::create(b, loc, takeX, g, zero), b);
    if (!gutils->isConstantValue(op->getOperand(1)))
      gutils->addToDiffe(op->getOperand(1),
                         POP::SIMDSelectOp::create(b, loc, takeX, zero, g), b);
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    if (gutils->isConstantValue(op->getResult(0)))
      return {};
    OpBuilder cb(gutils->getNewFromOriginal(op));
    return {gutils->initAndPushCache(
                gutils->getNewFromOriginal(op->getOperand(0)), cb),
            gutils->initAndPushCache(
                gutils->getNewFromOriginal(op->getOperand(1)), cb)};
  }
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
};

Value floatConst(OpBuilder &b, Location loc, Type type, double v) {
  auto simd = cast<KGEN::SIMDType>(type);
  KGEN::KGENDType dtype = *simd.getResolvedDType();
  APFloat f(v);
  bool lost;
  f.convert(*dtype.getFloatSemantics(), APFloat::rmNearestTiesToEven, &lost);
  return KGEN::ParamConstantOp::create(
      b, loc, KGEN::SIMDAttr::get(KGEN::DTypeValue(f, dtype), simd));
}

/// Unary math intrinsics; the argument may come packed in a one-field struct.
struct IntrinsicReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<IntrinsicReverse,
                                                       POP::CallLLVMIntrinsicOp> {
  static StringRef name(Operation *op) {
    return cast<StringAttr>(op->getAttr("intrin")).getValue();
  }
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    if (op->getNumResults() != 1 || gutils->isConstantValue(op->getResult(0)))
      return success();
    Location loc = op->getLoc();
    Value res = op->getResult(0);
    Type t = res.getType();
    Value arg = gutils->popCache(caches[0], b);
    bool packed = isa<KGEN::StructType>(arg.getType());
    Value x = packed ? Value(KGEN::StructExtractOp::create(b, loc, arg, 0u)) : arg;
    Value g = gutils->diffe(res, b);
    gutils->zeroDiffe(res, b);
    auto call = [&](StringRef fn) -> Value {
      Operation *c = b.clone(*gutils->getNewFromOriginal(op));
      c->setOperand(0, arg);
      c->setAttr("intrin", StringAttr::get(fn, cast<StringAttr>(op->getAttr("intrin")).getType()));
      return c->getResult(0);
    };
    StringRef fn = name(op);
    Value dx;
    if (fn == "llvm.sqrt")
      dx = POP::DivOp::create(b, loc, POP::MulOp::create(b, loc, g, floatConst(b, loc, t, 0.5)),
                              call("llvm.sqrt"));
    else if (fn == "llvm.sin")
      dx = POP::MulOp::create(b, loc, g, call("llvm.cos"));
    else if (fn == "llvm.cos")
      dx = POP::NegOp::create(b, loc, POP::MulOp::create(b, loc, g, call("llvm.sin")));
    else if (fn == "llvm.exp")
      dx = POP::MulOp::create(b, loc, g, call("llvm.exp"));
    else if (fn == "llvm.log")
      dx = POP::DivOp::create(b, loc, g, x);
    else if (fn == "llvm.fabs")
      dx = POP::SIMDSelectOp::create(
          b, loc,
          POP::CmpOp::create(b, loc, KGEN::CmpPredicate::GE, x,
                             cast<AutoDiffTypeInterface>(t).createNullValue(b, loc)),
          g, POP::NegOp::create(b, loc, g));
    else
      return op->emitError("no derivative for intrinsic ") << fn;
    Value operand = op->getOperand(0);
    if (!gutils->isConstantValue(operand))
      gutils->addToDiffe(operand,
                         packed ? Value(KGEN::StructCreateOp::create(
                                      b, loc, operand.getType(), ValueRange{dx}))
                                : dx,
                         b);
    return success();
  }
  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    if (op->getNumResults() != 1 || gutils->isConstantValue(op->getResult(0)))
      return {};
    OpBuilder cb(gutils->getNewFromOriginal(op));
    return {gutils->initAndPushCache(
        gutils->getNewFromOriginal(op->getOperand(0)), cb)};
  }
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
};

struct FuncOpInterface
    : public AutoDiffFunctionInterface::ExternalModel<FuncOpInterface,
                                                      KGEN::FuncOp> {
  void transformResultTypes(Operation *, SmallVectorImpl<Type> &) const {}
  StringRef getFunctionTypeAttrName(Operation *) const {
    return "funcTypeGenerator";
  }
  StringRef getArgAttrsAttrName(Operation *) const { return "fnArgAttrs"; }
  void detachFromPrimalDefinition(Operation *self) const {
    auto fn = cast<KGEN::FuncOp>(self);
    fn.setExportKind(KGEN::ExportKind::NotExported);
    fn.removeLinkageNameAttr();
  }
  Operation *createCall(Operation *self, OpBuilder &b, Location loc,
                        ValueRange args) const {
    auto fn = cast<KGEN::FuncOp>(self);
    return KGEN::CallOp::create(b, loc, KGEN::SymbolConstantAttr::get(fn), args);
  }
  Operation *createReturn(Operation *, OpBuilder &b, Location loc,
                          ValueRange args) const {
    return HLCF::ReturnOp::create(b, loc, args);
  }
};

#include "Autodiff/Derivatives.inc"

} // namespace

void M::Autodiff::registerInterfaces(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, KGEN::KGENDialect *) {
    KGEN::SIMDType::attachInterface<SIMDTypeInterface>(*ctx);
    KGEN::FuncOp::attachInterface<FuncOpInterface>(*ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, POP::POPDialect *,
                            HLCF::HLCFDialect *) {
    ::registerInterfaces(ctx);
    POP::AddOp::attachInterface<FloatOnlyActivity<POP::AddOp>>(*ctx);
    POP::SubOp::attachInterface<FloatOnlyActivity<POP::SubOp>>(*ctx);
    POP::MulOp::attachInterface<FloatOnlyActivity<POP::MulOp>>(*ctx);
    POP::DivOp::attachInterface<FloatOnlyActivity<POP::DivOp>>(*ctx);
    POP::NegOp::attachInterface<FloatOnlyActivity<POP::NegOp>>(*ctx);
    POP::FMAOp::attachInterface<FloatOnlyActivity<POP::FMAOp>>(*ctx);
    POP::SelectOp::attachInterface<SelectActivity>(*ctx);
    POP::SIMDSelectOp::attachInterface<FloatDataActivity<POP::SIMDSelectOp, 0>>(*ctx);
    POP::SIMDInsertElementOp::attachInterface<
        FloatDataActivity<POP::SIMDInsertElementOp, 2>>(*ctx);
    POP::SIMDExtractElementOp::attachInterface<
        FloatDataActivity<POP::SIMDExtractElementOp, 1>>(*ctx);
    POP::CastOp::attachInterface<FloatDataActivity<POP::CastOp, -1>>(*ctx);
    POP::CastOp::attachInterface<CastReverse>(*ctx);
    POP::CallLLVMIntrinsicOp::attachInterface<
        FloatOnlyActivity<POP::CallLLVMIntrinsicOp>>(*ctx);
    POP::CallLLVMIntrinsicOp::attachInterface<IntrinsicReverse>(*ctx);
    POP::MaxOp::attachInterface<FloatOnlyActivity<POP::MaxOp>>(*ctx);
    POP::MinOp::attachInterface<FloatOnlyActivity<POP::MinOp>>(*ctx);
    POP::MaxOp::attachInterface<MinMaxReverse<POP::MaxOp, true>>(*ctx);
    POP::MinOp::attachInterface<MinMaxReverse<POP::MinOp, false>>(*ctx);
  });
}
