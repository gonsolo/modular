load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "enzyme-tblgen-hdrs",
    hdrs = glob(["tools/enzyme-tblgen/*.h"]),
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TableGen",
        "@llvm-project//llvm:config",
    ],
)

cc_binary(
    name = "enzyme-tblgen",
    srcs = glob(["tools/enzyme-tblgen/*.cpp"]),
    visibility = ["//visibility:public"],
    deps = [
        ":enzyme-tblgen-hdrs",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TableGen",
        "@llvm-project//llvm:config",
    ],
)

td_library(
    name = "LLVMExtDialectTdFiles",
    srcs = [
        "Enzyme/MLIR/Dialect/LLVMExt/Dialect.td",
    ],
    includes = ["."],
    deps = [
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfaces",
    ],
)

td_library(
    name = "EnzymeDialectTdFiles",
    srcs = [
        "Enzyme/MLIR/Dialect/Dialect.td",
        "Enzyme/MLIR/Dialect/EnzymeEnums.td",
    ],
    includes = ["."],
    deps = [
        "@llvm-project//mlir:ArithOpsTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:LoopLikeInterfaceTdFiles",
        "@llvm-project//mlir:MemorySlotInterfacesTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
        "@llvm-project//mlir:ViewLikeInterfaceTdFiles",
    ],
)

td_library(
    name = "ImpulseDialectTdFiles",
    srcs = [
        "Enzyme/MLIR/Dialect/Impulse/Dialect.td",
        "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.td",
    ],
    includes = ["."],
    deps = [
        ":EnzymeDialectTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:LoopLikeInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
        "@llvm-project//mlir:ViewLikeInterfaceTdFiles",
    ],
)

cc_library(
    name = "LLVMExtDialect",
    srcs = [
        "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtDialect.cpp",
        "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.cpp",
    ],
    hdrs = [
        "Enzyme/MLIR/Dialect/LLVMExt/LLVMExt.h",
    ],
    strip_include_prefix = "Enzyme/MLIR",
    visibility = ["//visibility:public"],
    deps = [
        ":LLVMExtIncGen",
        "@llvm-project//mlir:LLVMDialect",
    ],
)

gentbl_cc_library(
    name = "LLVMExtIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=llvm_ext",
            ],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOpsDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=llvm_ext",
            ],
            "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOpsDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/LLVMExt/LLVMExtOps.td",
    deps = [
        ":LLVMExtDialectTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymeOpsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Enzyme/MLIR/Dialect/EnzymeOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Enzyme/MLIR/Dialect/EnzymeOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeOpsDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeOpsDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

td_library(
    name = "EnzymePassesTdFiles",
    srcs = [
    ],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymePassesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=enzyme",
            ],
            "Enzyme/MLIR/Passes/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Passes/Passes.td",
    deps = [":EnzymePassesTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeTypesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-typedef-decls"],
            "Enzyme/MLIR/Dialect/EnzymeOpsTypes.h.inc",
        ),
        (
            ["-gen-typedef-defs"],
            "Enzyme/MLIR/Dialect/EnzymeOpsTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeEnumsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-enum-decls"],
            "Enzyme/MLIR/Dialect/EnzymeEnums.h.inc",
        ),
        (
            ["-gen-enum-defs"],
            "Enzyme/MLIR/Dialect/EnzymeEnums.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeEnums.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeAttributeInterfacesIncGen",
    tbl_outs = [
        (
            ["-gen-attr-interface-decls"],
            "Enzyme/MLIR/Dialect/EnzymeAttributeInterfaces.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeAttributesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            [
                "-gen-attrdef-decls",
                "-attrdefs-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeAttributes.h.inc",
        ),
        (
            [
                "-gen-attrdef-defs",
                "-attrdefs-dialect=enzyme",
            ],
            "Enzyme/MLIR/Dialect/EnzymeAttributes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/EnzymeOps.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseOpsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseTypesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-typedef-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsTypes.h.inc",
        ),
        (
            ["-gen-typedef-defs"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseOpsTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseEnumsIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            ["-gen-enum-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.h.inc",
        ),
        (
            ["-gen-enum-defs"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseEnums.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseAttributesIncGen",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [
        (
            [
                "-gen-attrdef-decls",
                "-attrdefs-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseAttributes.h.inc",
        ),
        (
            [
                "-gen-attrdef-defs",
                "-attrdefs-dialect=impulse",
            ],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseAttributes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "ImpulseAttributeInterfacesIncGen",
    tbl_outs = [
        (
            ["-gen-attr-interface-decls"],
            "Enzyme/MLIR/Dialect/Impulse/ImpulseAttributeInterfaces.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Dialect/Impulse/ImpulseOps.td",
    deps = [":ImpulseDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeTypeInterfacesIncGen",
    strip_include_prefix = "Enzyme",
    tbl_outs = [
        (
            ["--gen-type-interface-decls"],
            "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.h.inc",
        ),
        (
            ["--gen-type-interface-defs"],
            "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Interfaces/AutoDiffTypeInterface.td",
    deps = [":EnzymeDialectTdFiles"],
)

gentbl_cc_library(
    name = "EnzymeOpInterfacesIncGen",
    strip_include_prefix = "Enzyme",
    tbl_outs = [
        (
            ["--gen-op-interface-decls"],
            "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.h.inc",
        ),
        (
            ["--gen-op-interface-defs"],
            "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Interfaces/AutoDiffOpInterface.td",
    deps = [":EnzymeDialectTdFiles"],
)

td_library(
    name = "OffsetViewInterfaceTdFiles",
    srcs = ["Enzyme/MLIR/Interfaces/OffsetViewInterface.td"],
    includes = ["."],
    deps = ["@llvm-project//mlir:ViewLikeInterfaceTdFiles"],
)

gentbl_cc_library(
    name = "OffsetViewInterfaceIncGen",
    strip_include_prefix = "Enzyme",
    tbl_outs = [
        (
            ["--gen-op-interface-decls"],
            "Enzyme/MLIR/Interfaces/OffsetViewInterface.h.inc",
        ),
        (
            ["--gen-op-interface-defs"],
            "Enzyme/MLIR/Interfaces/OffsetViewInterface.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Enzyme/MLIR/Interfaces/OffsetViewInterface.td",
    deps = [":OffsetViewInterfaceTdFiles"],
)

td_library(
    name = "ImplementationsCommonTdFiles",
    includes = ["Enzyme/MLIR"],
    srcs = [
        "Enzyme/MLIR/Implementations/Common.td",
    ],
)

gentbl_cc_library(
    name = "affine-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/AffineDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/AffineDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "linalg-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/LinalgDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/LinalgDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "arith-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/ArithDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/ArithDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "complex-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/ComplexDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/ComplexDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "llvm-ext-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/LLVMExtDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/LLVMExtDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "llvm-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/LLVMDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/LLVMDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "nvvm-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/NVVMDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/NVVMDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "scf-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/SCFDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/SCFDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "cf-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/CFDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/CFDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "memref-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/MemRefDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/MemRefDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "math-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/MathDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/MathDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "func-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/FuncDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/FuncDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "enzyme-derivatives",
    strip_include_prefix = "Enzyme/MLIR",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Enzyme/MLIR/Implementations/EnzymeDerivatives.inc",
    )],
    tblgen = ":enzyme-tblgen",
    td_file = "Enzyme/MLIR/Implementations/EnzymeDerivatives.td",
    deps = [":ImplementationsCommonTdFiles"],
)

cc_library(
    name = "EnzymeMLIR",
    srcs = glob([
        "Enzyme/MLIR/Dialect/*.cpp",
        "Enzyme/MLIR/Dialect/Impulse/*.cpp",
        "Enzyme/MLIR/Passes/*.cpp",
        "Enzyme/MLIR/Interfaces/*.cpp",
        "Enzyme/MLIR/Analysis/*.cpp",
        "Enzyme/MLIR/Implementations/*.cpp",
    ]),
    hdrs = glob([
        "Enzyme/MLIR/Dialect/*.h",
        "Enzyme/MLIR/Dialect/Impulse/*.h",
        "Enzyme/MLIR/Passes/*.h",
        "Enzyme/MLIR/Interfaces/*.h",
        "Enzyme/MLIR/Analysis/*.h",
        "Enzyme/MLIR/Implementations/*.h",
        "Enzyme/EnzymeCallMarkers.h",
        "Enzyme/PassUtils.h",
        "Enzyme/Utils.h",
        "Enzyme/TypeAnalysis/*.h",
    ]),
    includes = [
        "Enzyme",
        "Enzyme/MLIR",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":OffsetViewInterfaceIncGen",
        ":EnzymeAttributeInterfacesIncGen",
        ":EnzymeAttributesIncGen",
        ":EnzymeEnumsIncGen",
        ":EnzymeOpInterfacesIncGen",
        ":EnzymeOpsIncGen",
        ":EnzymePassesIncGen",
        ":EnzymeTypeInterfacesIncGen",
        ":EnzymeTypesIncGen",
        ":ImpulseAttributeInterfacesIncGen",
        ":ImpulseAttributesIncGen",
        ":ImpulseEnumsIncGen",
        ":ImpulseOpsIncGen",
        ":ImpulseTypesIncGen",
        ":LLVMExtDialect",
        ":affine-derivatives",
        ":arith-derivatives",
        ":cf-derivatives",
        ":complex-derivatives",
        ":enzyme-derivatives",
        ":func-derivatives",
        ":linalg-derivatives",
        ":llvm-derivatives",
        ":llvm-ext-derivatives",
        ":math-derivatives",
        ":memref-derivatives",
        ":nvvm-derivatives",
        ":scf-derivatives",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:Demangle",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@llvm-project//llvm:TransformUtils",
        "@llvm-project//llvm:config",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AffineUtils",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:CastInterfaces",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:ConversionPasses",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InliningUtils",
        "@llvm-project//mlir:LLVMCommonConversion",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:LinalgInterfaces",
        "@llvm-project//mlir:LinalgStructuredOpsIncGen",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:LoopLikeInterface",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Rewrite",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:ShapeDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:ViewLikeInterface",
    ],
)

cc_binary(
    name = "enzymemlir-opt",
    srcs = ["Enzyme/MLIR/enzymemlir-opt.cpp"],
    includes = ["Enzyme/MLIR"],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeMLIR",
        ":LLVMExtDialect",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AffineTransforms",
        "@llvm-project//mlir:AllPassesAndDialects",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ConversionPasses",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LLVMIRTransforms",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MlirOptLib",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:Transforms",
    ],
)
