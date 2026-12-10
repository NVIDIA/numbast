#include "acme_dialect/Dialect/Acme/IR/AcmeOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace ::mlir::acme;

#define GET_OP_CLASSES
#include "acme_dialect/Dialect/Acme/IR/AcmeOps.cpp.inc"
