include "Implementations/Common.td"

class PopInst<string m> : Inst<m, "POP">;

def PopAdd : PopInst<"AddOp">;
def PopSub : PopInst<"SubOp">;
def PopMul : PopInst<"MulOp">;
def PopDiv : PopInst<"DivOp">;
def PopNeg : PopInst<"NegOp">;

def : MLIRDerivative<"POP", "AddOp", (Op $x, $y),
                    [(DiffeRet), (DiffeRet)]>;
def : MLIRDerivative<"POP", "SubOp", (Op $x, $y),
                    [(DiffeRet), (PopNeg (DiffeRet))]>;
def : MLIRDerivative<"POP", "MulOp", (Op $x, $y),
                    [(PopMul (DiffeRet), $y), (PopMul (DiffeRet), $x)]>;
def : MLIRDerivative<"POP", "DivOp", (Op $x, $y),
                    [(PopDiv (DiffeRet), $y),
                     (PopNeg (PopMul (PopDiv (DiffeRet), $y), (PopDiv $x, $y)))]>;
def : MLIRDerivative<"POP", "NegOp", (Op $x), [(PopNeg (DiffeRet))]>;
def : MLIRDerivative<"POP", "FMAOp", (Op $x, $y, $z),
                    [(PopMul (DiffeRet), $y), (PopMul (DiffeRet), $x), (DiffeRet)]>;

def : InactiveOp<"KGEN", "ParamConstantOp">;
def : InactiveOp<"POP", "CmpOp">;
def : InactiveOp<"POP", "CastToBuiltinOp">;

def : ReturnOp<"HLCF", "ReturnOp">;

def : AllocationOp<"POP", "StackAllocationOp">;
def : InactiveOp<"POP", "StackAllocLifetimeStartOp">;
def : InactiveOp<"POP", "StackAllocLifetimeEndOp">;

def PopInsertElement : PopInst<"SIMDInsertElementOp">;
def PopExtractElement : PopInst<"SIMDExtractElementOp">;
def PopZero : ConstantFP<"0", "KGEN", "ParamConstantOp">;

def : MLIRDerivative<"POP", "SIMDExtractElementOp", (Op $vector, $position),
                    [(PopInsertElement (PopZero $vector), (DiffeRet), $position),
                     (AssertingInactiveArg)]>;
def : MLIRDerivative<"POP", "SIMDInsertElementOp", (Op $vector, $value, $position),
                    [(PopInsertElement (DiffeRet), (PopZero $value), $position),
                     (PopExtractElement (DiffeRet), $position),
                     (AssertingInactiveArg)]>;

def PopSelect : PopInst<"SelectOp">;
def : MLIRDerivative<"POP", "SelectOp", (Op $cond, $x, $y),
                    [(AssertingInactiveArg),
                     (PopSelect $cond, (DiffeRet), (PopZero $x)),
                     (PopSelect $cond, (PopZero $x), (DiffeRet))]>;

def PopSimdSelect : PopInst<"SIMDSelectOp">;
def : MLIRDerivative<"POP", "SIMDSelectOp", (Op $cond, $x, $y),
                    [(AssertingInactiveArg),
                     (PopSimdSelect $cond, (DiffeRet), (PopZero $x)),
                     (PopSimdSelect $cond, (PopZero $x), (DiffeRet))]>;

// Piecewise constant: zero derivative almost everywhere.
def : InactiveOp<"POP", "FloorOp">;
def : InactiveOp<"POP", "CeilOp">;
def : InactiveOp<"POP", "TruncOp">;
def : InactiveOp<"POP", "RoundOp">;
