//===- Structs.cpp - Enzyme-MLIR rules for kgen.struct values -------------===//
//
// Structs passed by value (SpectralSample, Tuple results) survive inlining;
// their gradient is a struct of the same type, built field by field.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENDialect.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "mlir/IR/DialectRegistry.h"

using namespace mlir;
using namespace mlir::enzyme;
namespace KGEN = M::KGEN;

namespace {

SmallVector<Type> fields(Type t) {
  return *cast<KGEN::StructType>(t).getElementTypes();
}

Value fieldZero(OpBuilder &b, Location loc, Type t) {
  if (auto iface = dyn_cast<AutoDiffTypeInterface>(t))
    if (!iface.isMutable())
      return iface.createNullValue(b, loc);
  return KGEN::ParamConstantOp::create(b, loc, M::UninitMemAttr::get(t));
}

Value extract(OpBuilder &b, Location loc, Value s, unsigned i) {
  return KGEN::StructExtractOp::create(b, loc, s, i);
}

Value replace(OpBuilder &b, Location loc, Value s, Value v, unsigned i) {
  return KGEN::StructReplaceOp::create(b, loc, v, s, i);
}

struct StructTypeInterface
    : public AutoDiffTypeInterface::ExternalModel<StructTypeInterface,
                                                  KGEN::StructType> {
  Attribute createNullAttr(Type) const { return nullptr; }
  Value createNullValue(Type self, OpBuilder &b, Location loc) const {
    SmallVector<Value> elems;
    for (Type t : fields(self))
      elems.push_back(fieldZero(b, loc, t));
    return KGEN::StructCreateOp::create(b, loc, self, elems);
  }
  Value createAddOp(Type self, OpBuilder &b, Location loc, Value x,
                    Value y) const {
    SmallVector<Value> elems;
    for (auto [i, t] : llvm::enumerate(fields(self))) {
      Value xi = extract(b, loc, x, i);
      auto iface = dyn_cast<AutoDiffTypeInterface>(t);
      elems.push_back(iface && !iface.isMutable()
                          ? iface.createAddOp(b, loc, xi, extract(b, loc, y, i))
                          : xi);
    }
    return KGEN::StructCreateOp::create(b, loc, self, elems);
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
  bool isZero(Type, Value) const { return false; }
  bool isZeroAttr(Type, Attribute) const { return false; }
  int64_t getApproxSize(Type self) const { return 64 * fields(self).size(); }
};

bool activeValue(Value v, MGradientUtilsReverse *gutils) {
  auto iface = dyn_cast<AutoDiffTypeInterface>(v.getType());
  return iface && !iface.isMutable() && !gutils->isConstantValue(v);
}

template <typename Derived, typename OpTy>
struct NoCacheReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<Derived, OpTy> {
  SmallVector<Value> cacheValues(Operation *, MGradientUtilsReverse *) const {
    return {};
  }
  LogicalResult createShadowValues(Operation *, OpBuilder &,
                                   MGradientUtilsReverse *) const {
    return success();
  }
};

struct ExtractReverse : NoCacheReverse<ExtractReverse, KGEN::StructExtractOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value>) const {
    auto ex = cast<KGEN::StructExtractOp>(op);
    if (!activeValue(ex, gutils))
      return success();
    Value g = gutils->diffe(ex, b);
    gutils->zeroDiffe(ex, b);
    Value container = ex.getContainer();
    if (!gutils->isConstantValue(container)) {
      auto iface = cast<AutoDiffTypeInterface>(container.getType());
      Value zero = iface.createNullValue(b, op->getLoc());
      gutils->addToDiffe(
          container,
          replace(b, op->getLoc(), zero, g,
                  static_cast<unsigned>(cast<IntegerAttr>(ex.getIndexAttr()).getInt())),
          b);
    }
    return success();
  }
};

struct ReplaceReverse : NoCacheReverse<ReplaceReverse, KGEN::StructReplaceOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value>) const {
    auto rep = cast<KGEN::StructReplaceOp>(op);
    if (gutils->isConstantValue(rep))
      return success();
    Location loc = op->getLoc();
    Value g = gutils->diffe(rep, b);
    gutils->zeroDiffe(rep, b);
    unsigned i = rep.getIndex();
    Value value = rep.getValue();
    if (activeValue(value, gutils))
      gutils->addToDiffe(value, extract(b, loc, g, i), b);
    Value container = rep.getContainer();
    if (!gutils->isConstantValue(container))
      gutils->addToDiffe(
          container, replace(b, loc, g, fieldZero(b, loc, value.getType()), i),
          b);
    return success();
  }
};

struct CreateReverse : NoCacheReverse<CreateReverse, KGEN::StructCreateOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &b,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value>) const {
    auto cr = cast<KGEN::StructCreateOp>(op);
    if (gutils->isConstantValue(cr))
      return success();
    Value g = gutils->diffe(cr, b);
    gutils->zeroDiffe(cr, b);
    for (auto [i, operand] : llvm::enumerate(cr.getElements()))
      if (activeValue(operand, gutils))
        gutils->addToDiffe(operand, extract(b, op->getLoc(), g, i), b);
    return success();
  }
};

} // namespace

void M::Autodiff::registerStructInterfaces(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, KGEN::KGENDialect *) {
    KGEN::StructType::attachInterface<StructTypeInterface>(*ctx);
    KGEN::StructExtractOp::attachInterface<ExtractReverse>(*ctx);
    KGEN::StructReplaceOp::attachInterface<ReplaceReverse>(*ctx);
    KGEN::StructCreateOp::attachInterface<CreateReverse>(*ctx);
  });
}
