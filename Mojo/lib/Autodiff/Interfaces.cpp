//===- Interfaces.cpp - Enzyme-MLIR interfaces for Mojo dialects ----------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "Mojo/HLCFDialect/HLCFDialect.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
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
    return KGEN::ParamConstantOp::create(b, loc,
                                         cast<TypedAttr>(createNullAttr(self)));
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
  });
}
