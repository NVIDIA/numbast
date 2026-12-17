set(LLVM_TARGET_DEFINITIONS AcmeDialect.td)
mlir_tablegen(AcmeDialect.h.inc -gen-dialect-decls -dialect=acme)
mlir_tablegen(AcmeDialect.cpp.inc -gen-dialect-defs -dialect=acme)
add_public_tablegen_target(MLIRAcmeDialectIncGen)

set(LLVM_TARGET_DEFINITIONS AcmeTypes.td)
mlir_tablegen(AcmeTypes.h.inc -gen-typedef-decls -typedefs-dialect=acme)
mlir_tablegen(AcmeTypes.cpp.inc -gen-typedef-defs -typedefs-dialect=acme)
add_public_tablegen_target(MLIRAcmeTypesIncGen)

set(LLVM_TARGET_DEFINITIONS AcmeOps.td)
mlir_tablegen(AcmeOps.h.inc -gen-op-decls)
mlir_tablegen(AcmeOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(MLIRAcmeOpsIncGen)
