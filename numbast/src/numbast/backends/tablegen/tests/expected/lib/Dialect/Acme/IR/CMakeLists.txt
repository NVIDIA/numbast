# Auto-generated. Do not edit by hand.

add_library(AcmeDialectObjects OBJECT
  AcmeDialect.cpp
  AcmeTypes.cpp
  AcmeOps.cpp
)
set_target_properties(AcmeDialectObjects PROPERTIES
  CXX_VISIBILITY_PRESET default
  POSITION_INDEPENDENT_CODE ON
)
add_dependencies(AcmeDialectObjects
  MLIRAcmeDialectIncGen
  MLIRAcmeTypesIncGen
  MLIRAcmeOpsIncGen
)

# MLIR is built -fno-rtti and emits no typeinfo. Without this the objects
# compile with RTTI on, reference `typeinfo for mlir::Dialect`, link
# cleanly, and fail at dlopen. add_mlir_library would have applied it.
llvm_update_compile_flags(AcmeDialectObjects)
