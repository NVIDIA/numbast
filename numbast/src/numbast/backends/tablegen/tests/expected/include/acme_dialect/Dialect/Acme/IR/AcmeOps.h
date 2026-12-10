#ifndef ACME_OPS_H
#define ACME_OPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "acme_dialect/Dialect/Acme/IR/AcmeDialect.h"
#include "acme_dialect/Dialect/Acme/IR/AcmeTypes.h"

#define GET_OP_CLASSES
#include "acme_dialect/Dialect/Acme/IR/AcmeOps.h.inc"

#endif // ACME_OPS_H
