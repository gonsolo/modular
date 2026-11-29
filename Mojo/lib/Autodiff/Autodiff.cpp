//===- Autodiff.cpp - Enzyme-MLIR differentiation of Mojo IR --------------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Dialect/Dialect.h"
#include "Dialect/Ops.h"
#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/POPDialect/POPOps.h"
#include "Mojo/TransformUtils/InliningUtils.h"
#include "Support/MDialect/MAttrs.h"
#include "Passes/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Analysis/SymbolTableAnalysis.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#include <cstdlib>

using namespace mlir;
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

/// A function value is a non-capturing closure or, as a parameter, a constant.
FlatSymbolRefAttr functionSymbol(Value v) {
  Operation *def = v.getDefiningOp();
  Attribute callee;
  if (auto closure = dyn_cast_if_present<KGEN::CreateClosureOp>(def)) {
    if (closure.getCaptures().empty())
      callee = closure.getCallee();
  } else if (auto cst = dyn_cast_if_present<KGEN::ParamConstantOp>(def)) {
    callee = cst.getValue();
  }
  auto sym = dyn_cast_if_present<KGEN::SymbolConstantAttr>(callee);
  return sym ? cast<FlatSymbolRefAttr>(sym.getSymbol()) : FlatSymbolRefAttr();
}

void eraseIfDead(Value v) {
  if (Operation *def = v.getDefiningOp())
    if (def->use_empty())
      def->erase();
}

/// register_vjp(vjp) inside f: every call of this instance of f gets
/// {mojo.vjp = @vjp}. The marker is found after elaboration, so generic
/// functions get the vjp instantiated with their own parameters.
LogicalResult convertRegisteredVjps(ModuleOp module) {
  SmallVector<POP::ExternalCallOp> marks;
  module.walk([&](POP::ExternalCallOp call) {
    if (cast<StringAttr>(call.getFuncAttr()).getValue() ==
        "__enzyme_register_vjp")
      marks.push_back(call);
  });
  if (marks.empty())
    return success();
  DenseMap<StringAttr, FlatSymbolRefAttr> vjps;
  for (POP::ExternalCallOp mark : marks) {
    auto fn = mark->getParentOfType<KGEN::FuncOp>();
    FlatSymbolRefAttr vjp = functionSymbol(mark.getOperands().front());
    if (!fn || !vjp)
      return mark.emitError("register_vjp needs a non-capturing function");
    vjps[fn.getSymNameAttr()] = vjp;
    Value v = mark.getOperands().front();
    mark.erase();
    eraseIfDead(v);
  }
  module.walk([&](KGEN::CallOp call) {
    auto it = vjps.find(call.getCalleeSymbol().getAttr());
    if (it != vjps.end() && !call->hasAttr("mojo.vjp"))
      call->setAttr("mojo.vjp", it->second);
  });
  return success();
}

/// with_vjp(f, vjp, args...) -> kgen.call @f(args) {mojo.vjp = @vjp}.
LogicalResult convertWithVjp(ModuleOp module, SymbolTable &symbols) {
  SmallVector<POP::ExternalCallOp> calls;
  module.walk([&](POP::ExternalCallOp call) {
    if (cast<StringAttr>(call.getFuncAttr()).getValue() == "__enzyme_with_vjp")
      calls.push_back(call);
  });
  for (POP::ExternalCallOp call : calls) {
    auto operands = call.getOperands();
    FlatSymbolRefAttr f = functionSymbol(operands[0]);
    FlatSymbolRefAttr vjp = functionSymbol(operands[1]);
    auto fn = f ? symbols.lookup<KGEN::FuncOp>(f.getValue()) : nullptr;
    if (!fn || !vjp)
      return call.emitError("with_vjp needs two non-capturing functions");
    OpBuilder b(call);
    auto newCall = KGEN::CallOp::create(b, call.getLoc(),
                                        KGEN::SymbolConstantAttr::get(fn),
                                        operands.drop_front(2));
    newCall->setAttr("mojo.vjp", vjp);
    call.replaceAllUsesWith(newCall.getResults());
    Value fv = operands[0], vv = operands[1];
    call.erase();
    eraseIfDead(fv);
    eraseIfDead(vv);
  }
  return success();
}

/// Enzyme-MLIR cannot yet reverse a call whose callee touches memory (it lacks
/// the overwritten-arguments analysis), so inline the callees.
LogicalResult inlineCallees(KGEN::FuncOp fn, SymbolTable &symbols) {
  for (int round = 0; round < 64; ++round) {
    SmallVector<KGEN::CallOp> calls;
    fn.walk([&](KGEN::CallOp call) {
      auto callee = symbols.lookup<KGEN::FuncOp>(
          call.getCalleeSymbol().getValue());
      if (callee && !callee.isExternal() && callee != fn &&
          !call->hasAttr("mojo.vjp"))
        calls.push_back(call);
    });
    if (calls.empty())
      return success();
    for (KGEN::CallOp call : calls) {
      auto callee =
          symbols.lookup<KGEN::FuncOp>(call.getCalleeSymbol().getValue());
      IRMapping map;
      auto [scope, singleExit] =
          KGEN::inlineRegion(map, call, callee.getBodyRegion());
      if (singleExit) {
        IRRewriter rewriter(fn.getContext());
        KGEN::foldTrivialLoop(rewriter, scope);
      }
    }
  }
  return fn.emitError("call nesting too deep to inline for differentiation");
}

/// Floats and structs of floats are their own tangent type: they are active,
/// and their gradient comes back as a value of the same type.
bool isDifferentiable(Type type) {
  if (isFloat(type))
    return true;
  auto st = dyn_cast<KGEN::StructType>(type);
  if (!st)
    return false;
  auto fields = st.getElementTypes();
  return fields && !fields->empty() && llvm::all_of(*fields, isDifferentiable);
}

/// `pop.external_call @__enzyme_autodiff*(closure, args...)` -> enzyme.autodiff.
/// Pointers are duplicated (next operand is the shadow), floats active, the
/// rest constant; a float result is seeded with 1.
struct ConvertEnzymeCallsPass
    : public PassWrapper<ConvertEnzymeCallsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertEnzymeCallsPass)
  StringRef getArgument() const override { return "mojo-convert-enzyme-calls"; }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    MLIRContext *ctx = module.getContext();
    auto act = [&](enzyme::Activity a) {
      return enzyme::ActivityAttr::get(ctx, a);
    };
    if (failed(convertWithVjp(module, symbols)) ||
        failed(convertRegisteredVjps(module)))
      return signalPassFailure();
    auto target = M::lookupTargetInfo(module);
    bool gpu = target && (target.isGPU() || target.getTriple().isSPIRV());
    SmallVector<POP::ExternalCallOp> calls;
    module.walk([&](POP::ExternalCallOp call) {
      if (cast<StringAttr>(call.getFuncAttr()).getValue().starts_with(
              "__enzyme_autodiff"))
        calls.push_back(call);
    });
    for (POP::ExternalCallOp call : calls) {
      auto operands = call.getOperands();
      FlatSymbolRefAttr sym = functionSymbol(operands.front());
      if (!sym) {
        call.emitError("first argument must be a non-capturing function");
        return signalPassFailure();
      }
      Value fnValue = operands.front();
      auto fn = symbols.lookup<FunctionOpInterface>(sym.getValue());
      if (auto kfn = dyn_cast<KGEN::FuncOp>(fn.getOperation()))
        if (failed(inlineCallees(kfn, symbols)) ||
            failed(M::Autodiff::normalizeLoops(kfn)))
          return signalPassFailure();
      if (std::getenv("MOJO_AD_DUMP_INPUT"))
        fn->print(llvm::errs());
      SmallVector<Attribute> argAct, retAct;
      SmallVector<Value> inputs;
      unsigned next = 1;
      for (Type type : fn.getArgumentTypes()) {
        if (next >= operands.size()) {
          call.emitError("too few arguments for the differentiated function");
          return signalPassFailure();
        }
        // detach(x) at the call site makes the argument constant.
        if (auto det = operands[next].getDefiningOp<enzyme::IgnoreDerivativesOp>()) {
          inputs.push_back(det.getInput());
          argAct.push_back(act(enzyme::Activity::enzyme_const));
          ++next;
          continue;
        }
        inputs.push_back(operands[next++]);
        if (isa<KGEN::PointerType>(type)) {
          argAct.push_back(act(enzyme::Activity::enzyme_dup));
          inputs.push_back(operands[next++]);
        } else if (isDifferentiable(type)) {
          argAct.push_back(act(enzyme::Activity::enzyme_active));
        } else {
          argAct.push_back(act(enzyme::Activity::enzyme_const));
        }
      }
      OpBuilder b(call);
      for (Type type : fn.getResultTypes()) {
        if (!isFloat(type)) {
          retAct.push_back(act(enzyme::Activity::enzyme_constnoneed));
          continue;
        }
        retAct.push_back(act(enzyme::Activity::enzyme_activenoneed));
        auto simd = cast<KGEN::SIMDType>(type);
        KGEN::KGENDType dtype = *simd.getResolvedDType();
        APFloat oneVal(1.0);
        bool lost;
        oneVal.convert(*dtype.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                       &lost);
        auto one = KGEN::SIMDAttr::get(KGEN::DTypeValue(oneVal, dtype), simd);
        inputs.push_back(KGEN::ParamConstantOp::create(b, call.getLoc(), one));
      }
      auto ad = enzyme::AutoDiffOp::create(
          b, call.getLoc(), call.getResultTypes(), sym, inputs,
          b.getArrayAttr(argAct), b.getArrayAttr(retAct));
      // GPU threads accumulate into shared shadows.
      ad.setAtomicAdd(gpu);
      call.replaceAllUsesWith(ad.getResults());
      call.erase();
      eraseIfDead(fnValue);
    }
  }
};

/// Enzyme puts the reverse sweep in blocks of its own; kgen.func is single
/// block, so fold the straight-line chain back together.
struct MergeBlocksPass
    : public PassWrapper<MergeBlocksPass,
                         InterfacePass<FunctionOpInterface>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MergeBlocksPass)
  StringRef getArgument() const override { return "mojo-ad-merge-blocks"; }

  void runOnOperation() override {
    Region &body = getOperation().getFunctionBody();
    for (bool changed = true; changed;) {
      changed = false;
      for (Block &block : body) {
        auto br = dyn_cast<cf::BranchOp>(block.getTerminator());
        if (!br)
          continue;
        Block *dest = br.getDest();
        if (dest == &block || !dest->getSinglePredecessor())
          continue;
        for (auto [arg, val] :
             llvm::zip(dest->getArguments(), br.getDestOperands()))
          arg.replaceAllUsesWith(val);
        br.erase();
        block.getOperations().splice(block.end(), dest->getOperations());
        dest->erase();
        changed = true;
        break;
      }
    }
    if (!body.hasOneBlock()) {
      getOperation().emitError(
          "derivative needs unstructured control flow, which kgen.func "
          "cannot hold");
      signalPassFailure();
    }
  }
};

/// Mojo keeps a module SymbolTableAnalysis alive across passes; register the
/// derivative functions Enzyme created. MOJO_AD_DUMP=1 prints the module.
struct SyncSymbolsPass
    : public PassWrapper<SyncSymbolsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SyncSymbolsPass)
  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (auto cached = getCachedAnalysis<SymbolTableAnalysis>()) {
      SymbolTable &table = cached->get().getTopLevelSymbolTable();
      for (Operation &op : module.getBody()->getOperations())
        if (auto name = op.getAttrOfType<StringAttr>(
                SymbolTable::getSymbolAttrName()))
          if (!table.lookup(name))
            table.insert(&op);
    }
    // detach() is the identity outside derivatives.
    module.walk([](enzyme::IgnoreDerivativesOp op) {
      op.replaceAllUsesWith(op.getInput());
      op->erase();
    });
    if (std::getenv("MOJO_AD_DUMP"))
      module.print(llvm::errs());
    markAllAnalysesPreserved();
  }
};

} // namespace

void M::Autodiff::registerDialects(DialectRegistry &registry) {
  registry.insert<enzyme::EnzymeDialect, arith::ArithDialect,
                  cf::ControlFlowDialect>();
  enzyme::registerCoreDialectAutodiffInterfaces(registry);
  registerInterfaces(registry);
  registerMemoryInterfaces(registry);
  registerControlFlowInterfaces(registry);
  registerStructInterfaces(registry);
  static bool registered = [] {
    PassRegistration<MergeBlocksPass>();
    PassRegistration<ConvertEnzymeCallsPass>();
    registerLoweringPasses();
    enzyme::registerenzymePasses();
    return true;
  }();
  (void)registered;
}

void M::Autodiff::loadDialects(MLIRContext *ctx) {
  ctx->loadDialect<enzyme::EnzymeDialect, arith::ArithDialect,
                   cf::ControlFlowDialect>();
}

void M::Autodiff::addPasses(OpPassManager &pm) {
  pm.addPass(std::make_unique<ConvertEnzymeCallsPass>());
  enzyme::DifferentiatePassOptions options;
  options.postpasses = "mojo-ad-merge-blocks,remove-unnecessary-enzyme-ops,"
                       "mojo-lower-enzyme-ops";
  pm.addPass(enzyme::createDifferentiatePass(options));
  pm.addPass(std::make_unique<SyncSymbolsPass>());
}
