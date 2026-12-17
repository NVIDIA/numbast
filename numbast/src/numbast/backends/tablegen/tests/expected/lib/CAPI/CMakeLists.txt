# Auto-generated. Do not edit by hand.
#
# Links no MLIR, on purpose. See the note in lib/Dialect/Acme/IR.

add_library(AcmeDialect SHARED
  AcmeRegistration.cpp
  $<TARGET_OBJECTS:AcmeDialectObjects>
)
set_target_properties(AcmeDialect PROPERTIES
  CXX_VISIBILITY_PRESET default
  POSITION_INDEPENDENT_CODE ON
)

# HandleLLVMOptions puts -Wl,-z,defs on every shared library, which rejects
# the undefined MLIR symbols this library exists to leave undefined.
target_link_options(AcmeDialect PRIVATE "LINKER:-z,undefs")
llvm_update_compile_flags(AcmeDialect)
