#include "acme_dialect/Dialect/Acme/IR/AcmeTypes.h"

#include "acme_dialect/Dialect/Acme/IR/AcmeDialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace ::mlir::acme;

#define GET_TYPEDEF_CLASSES
#include "acme_dialect/Dialect/Acme/IR/AcmeTypes.cpp.inc"
