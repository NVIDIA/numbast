// Auto-generated. Do not edit by hand.
//
// C-API registration for the acme dialect. Build this into a SHARED library
// with the MLIR core symbols left undefined (resolved at dlopen time from the
// host's already-loaded MLIR), then from Python:
//
//     lib = ctypes.CDLL("libAcmeDialect.so", mode=ctypes.RTLD_GLOBAL)
//     lib.acmeRegisterAndLoad(raw_mlir_context_ptr)
//
// where raw_mlir_context_ptr is the void* inside the bindings' Context capsule.

#include "mlir-c/IR.h"
#include "mlir/CAPI/Registration.h"

#include "acme_dialect/Dialect/Acme/IR/AcmeDialect.h"

using namespace mlir;

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Acme, acme, ::mlir::acme::AcmeDialect)

extern "C" void acmeRegisterAndLoad(MlirContext context) {
  MlirDialectHandle handle = mlirGetDialectHandle__acme__();
  mlirDialectHandleRegisterDialect(handle, context);
  mlirDialectHandleLoadDialect(handle, context);
}
