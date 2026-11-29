//===- ControlFlow.cpp - Enzyme-MLIR rules for HLCF control flow ----------===//
//
// HLCF regions exit through hlcf.yield (to the parent if), hlcf.continue and
// hlcf.break (to a loop, possibly from inside nested ifs). The reverse rules
// need loops in a normal form: every break/continue is replaced by an exit
// state yielded out of the ifs, and the body ends in one decision.
//
//===----------------------------------------------------------------------===//

#include "Mojo/Autodiff/Autodiff.h"

#include "Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Interfaces/AutoDiffOpInterface.h"
#include "Interfaces/AutoDiffTypeInterface.h"
#include "Interfaces/GradientUtils.h"
#include "Interfaces/GradientUtilsReverse.h"
#include "Passes/RemovalUtils.h"
#include "Mojo/HLCFDialect/HLCFDialect.h"
#include "Mojo/HLCFDialect/HLCFOps.h"
#include "Mojo/Interpreter/InterpreterAttrs.h"
#include "Mojo/KGENDialect/KGENAttrs.h"
#include "Mojo/KGENDialect/KGENOps.h"
#include "Mojo/KGENDialect/KGENTypes.h"
#include "Mojo/POPDialect/POPOps.h"
#include "mlir/IR/DialectRegistry.h"

using namespace mlir;
using namespace mlir::enzyme;
namespace KGEN = M::KGEN;
namespace POP = M::KGEN::POP;
namespace HLCF = M::HLCF;

namespace {

//===----------------------------------------------------------------------===//
// Shared helpers
//===----------------------------------------------------------------------===//

HLCF::LoopOp targetLoop(Operation *term) {
  StringAttr label;
  if (auto br = dyn_cast<HLCF::BreakOp>(term))
    label = br.getLabelAttr();
  else if (auto cont = dyn_cast<HLCF::ContinueOp>(term))
    label = cont.getLabelAttr();
  else
    return {};
  for (Operation *p = term->getParentOp(); p; p = p->getParentOp())
    if (auto loop = dyn_cast<HLCF::LoopOp>(p))
      if (!label || loop.getLabelAttr() == label)
        return loop;
  return {};
}

template <typename ExitOp>
SmallVector<ExitOp> exitsOf(HLCF::LoopOp loop) {
  SmallVector<ExitOp> exits;
  loop.getBody().walk([&](ExitOp exit) {
    if (targetLoop(exit) == loop)
      exits.push_back(exit);
  });
  return exits;
}

Type boolType(MLIRContext *ctx) {
  return KGEN::SIMDAttr::getScalarBool(ctx, true).getType();
}

Value boolConst(OpBuilder &b, Location loc, bool v) {
  return KGEN::ParamConstantOp::create(
      b, loc, KGEN::SIMDAttr::getScalarBool(b.getContext(), v));
}

Type indexType(MLIRContext *ctx) {
  return KGEN::SIMDType::get(ctx, 1, KGEN::KGENDType(KGEN::KGENDType::index));
}

Value indexConst(OpBuilder &b, Location loc, uint64_t v) {
  return KGEN::ParamConstantOp::create(
      b, loc,
      KGEN::SIMDAttr::get(v, cast<KGEN::SIMDType>(indexType(b.getContext()))));
}

Value undefOf(OpBuilder &b, Location loc, Type type) {
  return KGEN::ParamConstantOp::create(b, loc, M::UninitMemAttr::get(type));
}

HLCF::IfOp createIf(OpBuilder &b, Location loc, TypeRange results, Value cond,
                    bool withYields) {
  auto ifOp = HLCF::IfOp::create(b, loc, results, cond);
  for (Region *r : {&ifOp.getThenRegion(), &ifOp.getElseRegion()}) {
    Block *blk = new Block();
    r->push_back(blk);
    if (withYields) {
      OpBuilder rb = OpBuilder::atBlockEnd(blk);
      HLCF::YieldOp::create(rb, loc);
    }
  }
  return ifOp;
}

/// Values that carry a gradient: float SIMD values and structs, not bools,
/// integers or pointers.
bool isActiveFloat(Value v, MGradientUtilsReverse *gutils) {
  if (auto simd = dyn_cast<KGEN::SIMDType>(v.getType())) {
    auto dtype = simd.getResolvedDType();
    if (!dtype || !dtype->isFloat())
      return false;
  }
  auto iface = dyn_cast<AutoDiffTypeInterface>(v.getType());
  return iface && !iface.isMutable() && !gutils->isConstantValue(v);
}

//===----------------------------------------------------------------------===//
// Data flow through HLCF regions, for Enzyme's activity analysis
//===----------------------------------------------------------------------===//

SmallVector<Value> terminatorUsers(Operation *term, Value val) {
  SmallVector<Value> users;
  for (auto [i, operand] : llvm::enumerate(term->getOperands())) {
    if (operand != val)
      continue;
    if (isa<HLCF::YieldOp>(term)) {
      Operation *parent = term->getParentOp();
      if (i < parent->getNumResults())
        users.push_back(parent->getResult(i));
    } else if (isa<HLCF::ContinueOp>(term)) {
      if (auto loop = targetLoop(term))
        users.push_back(loop.getBodyBlock().getArgument(i));
    } else if (isa<HLCF::BreakOp>(term)) {
      if (auto loop = targetLoop(term))
        users.push_back(loop->getResult(i));
    }
  }
  return users;
}

struct IfDataFlow
    : public ADDataFlowOpInterface::ExternalModel<IfDataFlow, HLCF::IfOp> {
  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   OpResult res) const {
    SmallVector<Value> in;
    for (Region &r : op->getRegions())
      if (!r.empty())
        if (auto y = dyn_cast<HLCF::YieldOp>(r.front().getTerminator()))
          in.push_back(y.getOperand(res.getResultNumber()));
    return in;
  }
  SmallVector<Value> getPotentialIncomingValuesArg(Operation *,
                                                   BlockArgument) const {
    return {};
  }
  SmallVector<Value> getPotentialTerminatorUsers(Operation *, Operation *term,
                                                 Value val) const {
    return terminatorUsers(term, val);
  }
};

struct LoopDataFlow
    : public ADDataFlowOpInterface::ExternalModel<LoopDataFlow, HLCF::LoopOp> {
  SmallVector<Value> getPotentialIncomingValuesRes(Operation *op,
                                                   OpResult res) const {
    SmallVector<Value> in;
    for (auto br : exitsOf<HLCF::BreakOp>(cast<HLCF::LoopOp>(op)))
      in.push_back(br.getOperand(res.getResultNumber()));
    return in;
  }
  SmallVector<Value> getPotentialIncomingValuesArg(Operation *op,
                                                   BlockArgument arg) const {
    auto loop = cast<HLCF::LoopOp>(op);
    SmallVector<Value> in{loop->getOperand(arg.getArgNumber())};
    for (auto cont : exitsOf<HLCF::ContinueOp>(loop))
      in.push_back(cont.getOperand(arg.getArgNumber()));
    return in;
  }
  SmallVector<Value> getPotentialTerminatorUsers(Operation *, Operation *term,
                                                 Value val) const {
    return terminatorUsers(term, val);
  }
};

//===----------------------------------------------------------------------===//
// hlcf.if: cache the condition, run the taken region backwards
//===----------------------------------------------------------------------===//

struct IfOpReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<IfOpReverse,
                                                       HLCF::IfOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto ifOp = cast<HLCF::IfOp>(op);
    Value cond = gutils->popCache(caches[0], builder);

    SmallVector<bool> active;
    SmallVector<Value> incoming;
    for (Value res : ifOp.getResults()) {
      active.push_back(isActiveFloat(res, gutils));
      if (active.back()) {
        incoming.push_back(gutils->diffe(res, builder));
        gutils->zeroDiffe(res, builder);
      }
    }

    auto revIf = createIf(builder, ifOp.getLoc(), {}, cond, true);
    bool valid = true;
    Region *oldRegs[] = {&ifOp.getThenRegion(), &ifOp.getElseRegion()};
    Region *newRegs[] = {&revIf.getThenRegion(), &revIf.getElseRegion()};
    for (auto [oldReg, newReg] : llvm::zip(oldRegs, newRegs)) {
      Block &oBB = oldReg->front();
      Block &revBB = newReg->front();
      OpBuilder rb(&revBB, revBB.end());
      rb.setInsertionPoint(revBB.getTerminator());
      for (Operation &inner : oBB)
        for (Value res : inner.getResults())
          if (isActiveFloat(res, gutils))
            gutils->zeroDiffe(res, rb);
      auto yield = cast<HLCF::YieldOp>(oBB.getTerminator());
      unsigned g = 0;
      for (auto [act, operand] : llvm::zip(active, yield.getOperands())) {
        if (!act)
          continue;
        if (!gutils->isConstantValue(operand))
          gutils->addToDiffe(operand, incoming[g], rb);
        ++g;
      }
      for (auto it = std::next(oBB.rbegin()); it != oBB.rend(); ++it)
        valid &= gutils->Logic.visitChild(&*it, rb, gutils).succeeded();
    }
    return success(valid);
  }

  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    auto ifOp = cast<HLCF::IfOp>(op);
    OpBuilder cb(gutils->getNewFromOriginal(op));
    return {gutils->initAndPushCache(
        gutils->getNewFromOriginal(ifOp.getCond()), cb)};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &,
                                   MGradientUtilsReverse *gutils) const {
    auto ifOp = cast<HLCF::IfOp>(op);
    if (!ifOp.getElifRegions().empty())
      return op->emitError("differentiating hlcf.if with elif regions");
    for (Region *r : {&ifOp.getThenRegion(), &ifOp.getElseRegion()})
      if (!isa<HLCF::YieldOp>(r->front().getTerminator()))
        return op->emitError("hlcf.if exits a region; loops must be "
                             "normalized before differentiation");
    for (Value res : ifOp.getResults()) {
      auto iface = dyn_cast<AutoDiffTypeInterface>(res.getType());
      if (iface && iface.isMutable() && !gutils->isConstantValue(res))
        return op->emitError("active pointer result of hlcf.if");
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// hlcf.loop in normal form: [body ops, hlcf.if %c {continue C} else {yield},
// hlcf.break B]. Forward counts iterations; reverse runs the body backwards
// that many times, carrying the adjoints of the loop-carried values.
//===----------------------------------------------------------------------===//

struct NormalForm {
  HLCF::ContinueOp cont;
  HLCF::BreakOp brk;
  Operation *decision; // the hlcf.if holding the continue, or null
};

std::optional<NormalForm> normalForm(HLCF::LoopOp loop) {
  Block &body = loop.getBodyBlock();
  auto brk = dyn_cast<HLCF::BreakOp>(body.getTerminator());
  if (!brk || targetLoop(brk) != loop)
    return std::nullopt;
  if (exitsOf<HLCF::BreakOp>(loop).size() != 1)
    return std::nullopt;
  auto conts = exitsOf<HLCF::ContinueOp>(loop);
  if (conts.empty())
    return NormalForm{nullptr, brk, nullptr};
  if (conts.size() != 1)
    return std::nullopt;
  Operation *decision = brk->getPrevNode();
  auto ifOp = dyn_cast_if_present<HLCF::IfOp>(decision);
  if (!ifOp || conts[0]->getParentOp() != ifOp ||
      conts[0]->getParentRegion() != &ifOp.getThenRegion() ||
      !ifOp.getElseRegion().front().without_terminator().empty() ||
      ifOp.getNumResults() != 0 ||
      &ifOp.getThenRegion().front().front() != conts[0].getOperation())
    return std::nullopt;
  return NormalForm{conts[0], brk, decision};
}

struct LoopOpReverse
    : public ReverseAutoDiffOpInterface::ExternalModel<LoopOpReverse,
                                                       HLCF::LoopOp> {
  LogicalResult createReverseModeAdjoint(Operation *op, OpBuilder &builder,
                                         MGradientUtilsReverse *gutils,
                                         SmallVector<Value> caches) const {
    auto loop = cast<HLCF::LoopOp>(op);
    Location loc = loop.getLoc();
    MLIRContext *ctx = op->getContext();
    NormalForm nf = *normalForm(loop);
    Block &oBB = loop.getBodyBlock();
    Value count = gutils->popCache(caches[0], builder);

    // Loop-carried slot i is active if its init, block argument or continue
    // operand is; result j if it or its break operand is.
    SmallVector<unsigned> carried, results;
    for (unsigned i = 0, e = loop->getNumOperands(); i < e; ++i) {
      bool act = isActiveFloat(oBB.getArgument(i), gutils) ||
                 isActiveFloat(loop->getOperand(i), gutils) ||
                 (nf.cont && isActiveFloat(nf.cont.getOperand(i), gutils));
      if (act)
        carried.push_back(i);
    }
    SmallVector<Value> inits{count};
    SmallVector<Type> types{indexType(ctx)};
    for (unsigned i : carried) {
      auto iface = cast<AutoDiffTypeInterface>(oBB.getArgument(i).getType());
      inits.push_back(iface.createNullValue(builder, loc));
      types.push_back(oBB.getArgument(i).getType());
    }
    for (unsigned j = 0, e = loop->getNumResults(); j < e; ++j) {
      Value res = loop->getResult(j);
      if (!isActiveFloat(res, gutils) &&
          !isActiveFloat(nf.brk.getOperand(j), gutils))
        continue;
      results.push_back(j);
      if (isActiveFloat(res, gutils)) {
        inits.push_back(gutils->diffe(res, builder));
        gutils->zeroDiffe(res, builder);
      } else {
        inits.push_back(cast<AutoDiffTypeInterface>(res.getType())
                            .createNullValue(builder, loc));
      }
      types.push_back(res.getType());
    }

    SmallVector<Type> resultTypes(types.begin() + 1,
                                  types.begin() + 1 + carried.size());
    auto rev = HLCF::LoopOp::create(builder, loc, resultTypes, inits,
                                    StringAttr());
    Block *rbb = new Block();
    rev.getBody().push_back(rbb);
    for (Type t : types)
      rbb->addArgument(t, loc);
    OpBuilder rb = OpBuilder::atBlockEnd(rbb);
    Value k = rbb->getArgument(0);
    ValueRange gradCarried = rbb->getArguments().slice(1, carried.size());
    ValueRange gradResults = rbb->getArguments().slice(1 + carried.size());

    // Exit once every forward iteration has been undone.
    Value zero = indexConst(rb, loc, 0);
    Value done = POP::CmpOp::create(rb, loc, KGEN::CmpPredicate::EQ, k, zero);
    auto exitIf = createIf(rb, loc, {}, done, false);
    {
      OpBuilder eb = OpBuilder::atBlockEnd(&exitIf.getThenRegion().front());
      HLCF::BreakOp::create(eb, loc, gradCarried, StringAttr());
      OpBuilder nb = OpBuilder::atBlockEnd(&exitIf.getElseRegion().front());
      HLCF::YieldOp::create(nb, loc);
    }
    Value last = POP::CmpOp::create(rb, loc, KGEN::CmpPredicate::EQ, k, count);
    Value kNext = POP::SubOp::create(rb, loc, k, indexConst(rb, loc, 1));

    mlir::enzyme::localizeGradients(rb, gutils, &oBB);

    // The last forward iteration left through the break, the others through
    // the continue.
    for (auto [g, j] : llvm::zip(gradResults, results)) {
      Value operand = nf.brk.getOperand(j);
      if (gutils->isConstantValue(operand))
        continue;
      auto iface = cast<AutoDiffTypeInterface>(operand.getType());
      Value add = POP::SelectOp::create(rb, loc, last, g,
                                        iface.createNullValue(rb, loc));
      gutils->addToDiffe(operand, add, rb);
    }
    if (nf.cont)
      for (auto [g, i] : llvm::zip(gradCarried, carried)) {
        Value operand = nf.cont.getOperand(i);
        if (gutils->isConstantValue(operand))
          continue;
        auto iface = cast<AutoDiffTypeInterface>(operand.getType());
        Value add = POP::SelectOp::create(rb, loc, last,
                                          iface.createNullValue(rb, loc), g);
        gutils->addToDiffe(operand, add, rb);
      }

    bool valid = true;
    for (auto it = std::next(oBB.rbegin()); it != oBB.rend(); ++it) {
      if (&*it == nf.decision)
        continue;
      valid &= gutils->Logic.visitChild(&*it, rb, gutils).succeeded();
    }

    SmallVector<Value> next{kNext};
    for (unsigned i : carried) {
      BlockArgument arg = oBB.getArgument(i);
      if (gutils->isConstantValue(arg)) {
        next.push_back(cast<AutoDiffTypeInterface>(arg.getType())
                           .createNullValue(rb, loc));
        continue;
      }
      next.push_back(gutils->diffe(arg, rb));
      gutils->zeroDiffe(arg, rb);
    }
    for (Value g : gradResults)
      next.push_back(cast<AutoDiffTypeInterface>(g.getType())
                         .createNullValue(rb, loc));
    HLCF::ContinueOp::create(rb, loc, next, StringAttr());

    for (auto [res, i] : llvm::zip(rev.getResults(), carried)) {
      Value init = loop->getOperand(i);
      if (!gutils->isConstantValue(init))
        gutils->addToDiffe(init, res, builder);
    }
    return success(valid);
  }

  SmallVector<Value> cacheValues(Operation *op,
                                 MGradientUtilsReverse *gutils) const {
    auto newLoop = cast<HLCF::LoopOp>(gutils->getNewFromOriginal(op));
    Location loc = op->getLoc();
    Type idx = indexType(op->getContext());
    OpBuilder b(newLoop);
    Value slot = POP::StackAllocationOp::create(
        b, loc, KGEN::PointerType::get(idx), /*count=*/1, TypedAttr(),
        /*markedLifetimes=*/false);
    POP::StoreOp::create(b, loc, indexConst(b, loc, 0), slot);
    OpBuilder ib = OpBuilder::atBlockBegin(&newLoop.getBodyBlock());
    Value n = POP::LoadOp::create(ib, loc, slot);
    POP::StoreOp::create(ib, loc,
                         POP::AddOp::create(ib, loc, n, indexConst(ib, loc, 1)),
                         slot);
    OpBuilder ab(newLoop->getBlock(), std::next(newLoop->getIterator()));
    return {gutils->initAndPushCache(POP::LoadOp::create(ab, loc, slot), ab)};
  }

  LogicalResult createShadowValues(Operation *op, OpBuilder &,
                                   MGradientUtilsReverse *gutils) const {
    auto loop = cast<HLCF::LoopOp>(op);
    if (!normalForm(loop))
      return op->emitError("hlcf.loop is not in the normal form the reverse "
                           "rule needs");
    for (BlockArgument arg : loop.getBodyBlock().getArguments()) {
      auto iface = dyn_cast<AutoDiffTypeInterface>(arg.getType());
      if (iface && iface.isMutable() && !gutils->isConstantValue(arg))
        return op->emitError("active pointer carried by hlcf.loop");
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Loop normalization
//===----------------------------------------------------------------------===//

bool containsExitOf(Operation *op, HLCF::LoopOp loop) {
  bool found = false;
  op->walk([&](Operation *inner) {
    if (isa<HLCF::BreakOp, HLCF::ContinueOp>(inner) &&
        targetLoop(inner) == loop)
      found = true;
  });
  return found;
}

/// The exit state yielded out of rewritten ifs: (isExit, isContinue, C..., B...).
struct ExitState {
  HLCF::LoopOp loop;
  SmallVector<Type> types;
  unsigned numC, numB;
};

SmallVector<Value> stateValues(OpBuilder &b, Location loc, ExitState &st,
                               bool isExit, bool isCont, ValueRange c,
                               ValueRange brk) {
  SmallVector<Value> v{boolConst(b, loc, isExit), boolConst(b, loc, isCont)};
  Block &body = st.loop.getBodyBlock();
  for (unsigned i = 0; i < st.numC; ++i)
    v.push_back(c.empty() ? Value(body.getArgument(i)) : c[i]);
  for (unsigned j = 0; j < st.numB; ++j)
    v.push_back(brk.empty() ? undefOf(b, loc, st.types[2 + st.numC + j])
                            : brk[j]);
  return v;
}

/// Rewrites `blk` (a region of an if inside the loop) so it never leaves
/// through break/continue; its terminator yields (extra..., state...).
LogicalResult rewriteBlock(Block *blk, TypeRange extra, ExitState &st) {
  Operation *pivot = nullptr;
  for (Operation &op : *blk)
    if (containsExitOf(&op, st.loop)) {
      pivot = &op;
      break;
    }
  Location loc = blk->getParentOp()->getLoc();
  auto undefExtra = [&](OpBuilder &b) {
    SmallVector<Value> v;
    for (Type t : extra)
      v.push_back(undefOf(b, loc, t));
    return v;
  };

  if (!pivot) {
    auto yield = dyn_cast<HLCF::YieldOp>(blk->getTerminator());
    if (!yield)
      return blk->getTerminator()->emitError("unexpected region terminator");
    OpBuilder b(yield);
    SmallVector<Value> v(yield.getOperands());
    llvm::append_range(v, stateValues(b, loc, st, false, false, {}, {}));
    HLCF::YieldOp::create(b, loc, v);
    yield->erase();
    return success();
  }

  if (isa<HLCF::BreakOp, HLCF::ContinueOp>(pivot)) {
    OpBuilder b(pivot);
    bool isCont = isa<HLCF::ContinueOp>(pivot);
    SmallVector<Value> v = undefExtra(b);
    llvm::append_range(
        v, stateValues(b, loc, st, true, isCont,
                       isCont ? pivot->getOperands() : ValueRange(),
                       isCont ? ValueRange() : pivot->getOperands()));
    HLCF::YieldOp::create(b, loc, v);
    pivot->erase();
    return success();
  }

  auto ifOp = dyn_cast<HLCF::IfOp>(pivot);
  if (!ifOp || !ifOp.getElifRegions().empty())
    return pivot->emitError("cannot normalize a loop exit inside this op");

  // The if yields its results plus the exit state.
  SmallVector<Type> ifTypes(ifOp.getResultTypes());
  llvm::append_range(ifTypes, st.types);
  OpBuilder b(ifOp);
  auto newIf = HLCF::IfOp::create(b, ifOp.getLoc(), ifTypes, ifOp.getCond());
  newIf.getThenRegion().takeBody(ifOp.getThenRegion());
  newIf.getElseRegion().takeBody(ifOp.getElseRegion());
  for (Region *r : {&newIf.getThenRegion(), &newIf.getElseRegion()})
    if (failed(rewriteBlock(&r->front(), ifOp.getResultTypes(), st)))
      return failure();
  for (auto [o, n] : llvm::zip(ifOp.getResults(), newIf.getResults()))
    o.replaceAllUsesWith(n);
  ifOp->erase();
  ValueRange state =
      newIf.getResults().drop_front(newIf.getNumResults() - st.types.size());

  // Everything after the if runs only if it did not exit.
  SmallVector<Type> guardTypes(extra);
  llvm::append_range(guardTypes, st.types);
  b.setInsertionPointAfter(newIf);
  auto guard = HLCF::IfOp::create(b, loc, guardTypes, state[0]);
  Block *exitBlk = new Block();
  guard.getThenRegion().push_back(exitBlk);
  Block *restBlk = new Block();
  guard.getElseRegion().push_back(restBlk);
  restBlk->getOperations().splice(restBlk->end(), blk->getOperations(),
                                  std::next(guard->getIterator()), blk->end());
  {
    OpBuilder eb = OpBuilder::atBlockEnd(exitBlk);
    SmallVector<Value> v = undefExtra(eb);
    llvm::append_range(v, state);
    HLCF::YieldOp::create(eb, loc, v);
  }
  if (failed(rewriteBlock(restBlk, extra, st)))
    return failure();
  OpBuilder tb = OpBuilder::atBlockEnd(blk);
  HLCF::YieldOp::create(tb, loc, guard.getResults());
  return success();
}

LogicalResult normalizeLoop(HLCF::LoopOp loop) {
  if (normalForm(loop))
    return success();
  MLIRContext *ctx = loop.getContext();
  Location loc = loop.getLoc();
  Block &body = loop.getBodyBlock();
  ExitState st{loop, {boolType(ctx), boolType(ctx)}, 0, 0};
  for (BlockArgument arg : body.getArguments())
    st.types.push_back(arg.getType());
  st.numC = body.getNumArguments();
  for (Type t : loop->getResultTypes())
    st.types.push_back(t);
  st.numB = loop->getNumResults();

  // Move the body into an always-taken if and rewrite it as a region.
  OpBuilder b = OpBuilder::atBlockBegin(&body);
  auto wrap = createIf(b, loc, st.types, boolConst(b, loc, true), false);
  Block *inner = &wrap.getThenRegion().front();
  inner->getOperations().splice(inner->end(), body.getOperations(),
                                std::next(wrap->getIterator()), body.end());
  {
    OpBuilder eb = OpBuilder::atBlockEnd(&wrap.getElseRegion().front());
    HLCF::YieldOp::create(
        eb, loc, stateValues(eb, loc, st, true, false, {}, {}));
  }
  if (failed(rewriteBlock(inner, {}, st)))
    return failure();

  // One decision at the end.
  OpBuilder eb = OpBuilder::atBlockEnd(&body);
  ValueRange state = wrap.getResults();
  auto decision = createIf(eb, loc, {}, state[1], false);
  {
    OpBuilder cb = OpBuilder::atBlockEnd(&decision.getThenRegion().front());
    HLCF::ContinueOp::create(cb, loc, state.slice(2, st.numC),
                             loop.getLabelAttr());
    OpBuilder yb = OpBuilder::atBlockEnd(&decision.getElseRegion().front());
    HLCF::YieldOp::create(yb, loc);
  }
  HLCF::BreakOp::create(eb, loc, state.slice(2 + st.numC, st.numB),
                        loop.getLabelAttr());
  return success();
}

/// if c0 {T0} elif {C1 -> c1} {T1} ... else {E}  ->  nested if/else, so every
/// if has exactly a then and an else region.
/// A condition region may pass values on; they arrive as arguments of the then
/// region after it and of the next arm (the final else included).
void buildElifChain(HLCF::IfOp op, Block *into, unsigned pair,
                    ValueRange carried) {
  Location loc = op.getLoc();
  auto elifs = op.getElifRegions();
  if (2 * pair == elifs.size()) {
    Block &e = op.getElseRegion().front();
    for (auto [arg, v] : llvm::zip(e.getArguments(), carried))
      arg.replaceAllUsesWith(v);
    e.eraseArguments(0, e.getNumArguments());
    into->getOperations().splice(into->end(), e.getOperations());
    return;
  }
  Block &condBlk = elifs[2 * pair].front();
  auto condYield = cast<HLCF::IfElifCondYieldOp>(condBlk.getTerminator());
  Value cond = condYield->getOperand(0);
  auto extras = condYield->getOperands().drop_front();
  into->getOperations().splice(into->end(), condBlk.getOperations(),
                               condBlk.begin(), condYield->getIterator());
  OpBuilder b = OpBuilder::atBlockEnd(into);
  auto inner = HLCF::IfOp::create(b, loc, op.getResultTypes(), cond);
  inner.getThenRegion().takeBody(elifs[2 * pair + 1]);
  Block &thenBlk = inner.getThenRegion().front();
  for (auto [arg, v] : llvm::zip(thenBlk.getArguments(), extras))
    arg.replaceAllUsesWith(v);
  thenBlk.eraseArguments(0, thenBlk.getNumArguments());
  Block *elseBlk = new Block();
  inner.getElseRegion().push_back(elseBlk);
  buildElifChain(op, elseBlk, pair + 1, extras);
  OpBuilder yb = OpBuilder::atBlockEnd(into);
  HLCF::YieldOp::create(yb, loc, inner.getResults());
}

void lowerElifs(Operation *fn) {
  SmallVector<HLCF::IfOp> ifs;
  fn->walk<WalkOrder::PostOrder>([&](HLCF::IfOp op) {
    if (!op.getElifRegions().empty())
      ifs.push_back(op);
  });
  for (HLCF::IfOp op : ifs) {
    OpBuilder b(op);
    auto outer =
        HLCF::IfOp::create(b, op.getLoc(), op.getResultTypes(), op.getCond());
    outer.getThenRegion().takeBody(op.getThenRegion());
    Block *elseBlk = new Block();
    outer.getElseRegion().push_back(elseBlk);
    buildElifChain(op, elseBlk, 0, {});
    op->replaceAllUsesWith(outer.getResults());
    op->erase();
  }
}

} // namespace

LogicalResult M::Autodiff::normalizeLoops(Operation *fn) {
  lowerElifs(fn);
  SmallVector<HLCF::LoopOp> loops;
  fn->walk<WalkOrder::PostOrder>([&](HLCF::LoopOp loop) {
    loops.push_back(loop);
  });
  for (HLCF::LoopOp loop : loops)
    if (failed(normalizeLoop(loop)))
      return failure();
  return success();
}

void M::Autodiff::registerControlFlowInterfaces(DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, HLCF::HLCFDialect *) {
    HLCF::IfOp::attachInterface<IfDataFlow>(*ctx);
    HLCF::IfOp::attachInterface<IfOpReverse>(*ctx);
    HLCF::LoopOp::attachInterface<LoopDataFlow>(*ctx);
    HLCF::LoopOp::attachInterface<LoopOpReverse>(*ctx);
  });
}
