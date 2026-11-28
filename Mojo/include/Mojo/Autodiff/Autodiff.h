//===- Autodiff.h - Enzyme-MLIR differentiation of Mojo IR ------*- C++ -*-===//
//
// Mojo dialects implement Enzyme-MLIR's interfaces; Enzyme differentiates
// elaborated kgen.func/pop/hlcf IR before it is lowered to LLVM.
//
//===----------------------------------------------------------------------===//

#ifndef MOJO_AUTODIFF_AUTODIFF_H
#define MOJO_AUTODIFF_AUTODIFF_H

namespace mlir {
class DialectRegistry;
class MLIRContext;
class OpPassManager;
} // namespace mlir

namespace M::Autodiff {

void registerDialects(mlir::DialectRegistry &registry);
void loadDialects(mlir::MLIRContext *ctx);
void registerInterfaces(mlir::DialectRegistry &registry);
void registerMemoryInterfaces(mlir::DialectRegistry &registry);

/// Lowers `__enzyme_autodiff*` external calls and runs Enzyme on the module.
void addPasses(mlir::OpPassManager &pm);

} // namespace M::Autodiff

#endif // MOJO_AUTODIFF_AUTODIFF_H
