#include "acme_dialect/Dialect/Acme/IR/AcmeDialect.h"
#include "acme_dialect/Dialect/Acme/IR/AcmeTypes.h"
#include "acme_dialect/Dialect/Acme/IR/AcmeOps.h"

using namespace mlir;
using namespace ::mlir::acme;

#include "acme_dialect/Dialect/Acme/IR/AcmeDialect.cpp.inc"

void AcmeDialect::initialize() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "acme_dialect/Dialect/Acme/IR/AcmeTypes.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "acme_dialect/Dialect/Acme/IR/AcmeOps.cpp.inc"
      >();
}
