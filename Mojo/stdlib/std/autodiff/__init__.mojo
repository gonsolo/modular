"""Reverse-mode automatic differentiation, done by Enzyme inside the compiler.

Activity follows the argument types: a pointer is followed by its shadow, which
receives the gradient; a floating-point argument is active and its gradient is
returned; every other argument is constant.
"""

from std.ffi import _get_kgen_string, external_call


@always_inline
def autodiff[
    F: TrivialRegisterPassable,
    //,
    f: F,
    return_type: TrivialRegisterPassable = NoneType,
    *Ts: AnyType,
](*args: *Ts) -> return_type:
    """Calls the reverse-mode derivative of `f` on `args`.

    Parameters:
        F: The type of `f`.
        f: The function to differentiate.
        return_type: The gradient of the active float argument, or `NoneType`.
        Ts: The argument types, shadows included.

    Args:
        args: The arguments of `f`, each pointer followed by its shadow.

    Returns:
        The gradient of the active float argument, if there is one.
    """
    var loaded = args.get_loaded_kgen_pack()
    comptime if return_type == NoneType:
        __mlir_op.`pop.external_call`[
            func=_get_kgen_string["__enzyme_autodiff"](), _type=None
        ](f, loaded)
        return rebind[return_type](None)
    else:
        return __mlir_op.`pop.external_call`[
            func=_get_kgen_string["__enzyme_autodiff"](), _type=return_type
        ](f, loaded)


@always_inline
def grad[f: def(Float64) thin -> Float64](x: Float64) -> Float64:
    """Returns df/dx at `x`.

    Parameters:
        f: A scalar function.

    Args:
        x: Where to take the derivative.

    Returns:
        The derivative of `f` at `x`.
    """
    return external_call["__enzyme_autodiff", Float64](f, x)


@always_inline
def detach[T: TrivialRegisterPassable](x: T) -> T:
    """Returns `x` with no derivative flowing through it.

    Parameters:
        T: The type of `x`.

    Args:
        x: The value to detach.

    Returns:
        `x`, treated as a constant by `autodiff`.
    """
    return __mlir_op.`enzyme.ignore_derivatives`[_type=T](x)


@always_inline
def with_vjp[
    F: TrivialRegisterPassable,
    G: TrivialRegisterPassable,
    //,
    f: F,
    vjp: G,
    return_type: TrivialRegisterPassable,
    *Ts: AnyType,
](*args: *Ts) -> return_type:
    """Calls `f`; under `autodiff` its derivative is `vjp`.

    `vjp` takes the arguments of `f`, each pointer followed by its shadow, then
    the gradient of the result, and returns the gradient of the active float
    argument.

    Parameters:
        F: The type of `f`.
        G: The type of `vjp`.
        f: The function to call.
        vjp: Its vector-Jacobian product.
        return_type: The result type of `f`.
        Ts: The argument types.

    Args:
        args: The arguments of `f`.

    Returns:
        `f(args)`.
    """
    var loaded = args.get_loaded_kgen_pack()
    return __mlir_op.`pop.external_call`[
        func=_get_kgen_string["__enzyme_with_vjp"](), _type=return_type
    ](f, vjp, loaded)


@always_inline
def register_vjp[G: TrivialRegisterPassable, //, vjp: G]():
    """Makes `vjp` the derivative of the enclosing function under `autodiff`.

    Call it first in a `@no_inline` function; `vjp` takes the function's
    arguments, each pointer followed by its shadow, then the gradient of the
    result. Give `vjp` the same parameters as the function, so every
    instantiation gets its own.

    Parameters:
        G: The type of `vjp`.
        vjp: The vector-Jacobian product.
    """
    __mlir_op.`pop.external_call`[
        func=_get_kgen_string["__enzyme_register_vjp"](), _type=None
    ](vjp)
