# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Emit the C++ and CMake around the generated ``.td`` files.

A dialect is not a set of TableGen definitions; it is a shared object that can
be loaded into an MLIR context. Between the two sit a handful of files that are
pure boilerplate but have to be exactly right: the headers that include what
mlir-tblgen's output references, the ``initialize()`` that registers the types
and ops, a C entry point so the dialect can be loaded by ``ctypes``, and the
CMake that runs mlir-tblgen and links the result.

None of it depends on the library being bound -- every file here is a function
of the model's dialect spec and of whether there is anything to register --
which is exactly why it is worth generating rather than copying by hand into
each new dialect.

Rendered from the model for the same reason the ``.td`` files are. The include
paths here have to be the ones the ``.td`` files already ``include``, the
namespace has to be the one TableGen emitted, and the CMake has to run exactly
the generators whose output the C++ includes. Each of those is one fact with
several readers, so each is read from :class:`DialectSpec` rather than spelled
again here.

The link model
--------------
The library this CMake declares deliberately leaves MLIR's core symbols
**undefined**, to be resolved at ``dlopen`` time against the MLIR already
loaded in the host process. Linking MLIR in here would create a second copy,
and because MLIR identifies a type by the address of a per-type static, two
copies are two disjoint type universes: a dialect registered through one is
absent from the other, ``isa<>`` across the boundary is false, and nothing
crashes.
"""

from numbast.backends.tablegen.model import DialectModel, DialectSpec

__all__ = ["render_scaffold_files"]


def render_scaffold_files(
    model: DialectModel, *, has_shim: bool = False
) -> dict:
    """Every non-TableGen file of a generated dialect, by relative path.

    Keyed by path rather than by bare name, unlike
    :func:`render_dialect_files`, because these span four directories and the
    paths are not incidental: CMake descends into them by name and the C++
    includes them by name.

    ``has_shim`` adds the runtime subdirectory. It is a parameter rather than
    a property of the model because the model does not describe a shim yet;
    when it does, this should read it from there.
    """
    dialect = model.dialect
    prefix = dialect.cpp_class_prefix
    has_types = bool(model.types)
    has_ops = bool(model.ops)

    ir = f"include/{dialect.ir_dir}"
    lib = f"lib/Dialect/{prefix}/IR"
    capi = "lib/CAPI"

    tree = {
        "CMakeLists.txt": _top_cmakelists(dialect, has_shim=has_shim),
        ".gitignore": "build/\n",
        f"{ir}/CMakeLists.txt": _include_cmakelists(
            dialect, has_types=has_types, has_ops=has_ops
        ),
        f"{ir}/{prefix}Dialect.h": _dialect_h(dialect),
        f"{lib}/CMakeLists.txt": _lib_cmakelists(
            dialect, has_types=has_types, has_ops=has_ops
        ),
        f"{lib}/{prefix}Dialect.cpp": _dialect_cpp(
            dialect, has_types=has_types, has_ops=has_ops
        ),
        f"{capi}/CMakeLists.txt": _capi_cmakelists(dialect),
        f"{capi}/{prefix}Registration.cpp": _capi_registration_cpp(dialect),
    }

    if has_types:
        tree[f"{ir}/{prefix}Types.h"] = _types_h(dialect)
        tree[f"{lib}/{prefix}Types.cpp"] = _types_cpp(dialect)
    if has_ops:
        tree[f"{ir}/{prefix}Ops.h"] = _ops_h(dialect, has_types=has_types)
        tree[f"{lib}/{prefix}Ops.cpp"] = _ops_cpp(dialect)
    if has_shim:
        tree[f"lib/Runtime/{prefix}/CMakeLists.txt"] = _runtime_cmakelists(
            dialect
        )

    return tree


def td_directory(dialect: DialectSpec) -> str:
    """Where :func:`render_dialect_files`' output belongs in this tree.

    The two halves are rendered separately and written by one caller, so the
    directory the CMake runs mlir-tblgen in is stated here rather than left
    for that caller to match by hand.
    """
    return f"include/{dialect.ir_dir}"


# -- dialect ---------------------------------------------------------------


def _dialect_h(dialect: DialectSpec) -> str:
    prefix = dialect.cpp_class_prefix
    guard = f"{prefix.upper()}_DIALECT_H"
    return f"""#ifndef {guard}
#define {guard}

#include "mlir/IR/Dialect.h"

#include "{dialect.ir_dir}/{prefix}Dialect.h.inc"

#endif // {guard}
"""


def _dialect_cpp(
    dialect: DialectSpec, *, has_types: bool, has_ops: bool
) -> str:
    """``initialize()`` registering whatever was emitted.

    The ``GET_TYPEDEF_LIST`` / ``GET_OP_LIST`` include-as-list idiom is how
    MLIR expects a dialect to enumerate its own contents. The guards are not
    hypothetical bookkeeping: ``initialize()`` must not reference a
    ``Types.cpp.inc`` that no generator was asked to produce.
    """
    prefix = dialect.cpp_class_prefix
    includes, blocks = [], []

    if has_types:
        includes.append(f'#include "{dialect.ir_dir}/{prefix}Types.h"')
        blocks.append(
            "  addTypes<\n"
            "#define GET_TYPEDEF_LIST\n"
            f'#include "{dialect.ir_dir}/{prefix}Types.cpp.inc"\n'
            "      >();"
        )
    if has_ops:
        includes.append(f'#include "{dialect.ir_dir}/{prefix}Ops.h"')
        blocks.append(
            "  addOperations<\n"
            "#define GET_OP_LIST\n"
            f'#include "{dialect.ir_dir}/{prefix}Ops.cpp.inc"\n'
            "      >();"
        )

    includes_block = "\n".join(includes)
    if includes_block:
        includes_block += "\n"
    body = "\n".join(blocks) or "  // Nothing registered yet."

    return f"""#include "{dialect.ir_dir}/{prefix}Dialect.h"
{includes_block}
using namespace mlir;
using namespace {dialect.cpp_namespace};

#include "{dialect.ir_dir}/{prefix}Dialect.cpp.inc"

void {prefix}Dialect::initialize() {{
{body}
}}
"""


# -- types -----------------------------------------------------------------


def _types_h(dialect: DialectSpec) -> str:
    prefix = dialect.cpp_class_prefix
    guard = f"{prefix.upper()}_TYPES_H"
    return f"""#ifndef {guard}
#define {guard}

#include "mlir/IR/Types.h"

#define GET_TYPEDEF_CLASSES
#include "{dialect.ir_dir}/{prefix}Types.h.inc"

#endif // {guard}
"""


def _types_cpp(dialect: DialectSpec) -> str:
    """Includes matter here.

    Because the dialect sets ``useDefaultTypePrinterParser``, mlir-tblgen also
    emits the dispatching ``parseType``/``printType`` into this ``.cpp.inc``.
    Those reference ``mlir::OptionalParseResult``, ``mlir::AsmPrinter`` and
    ``mlir::DialectAsmParser``, which live in ``DialectImplementation.h``.
    Without it the build fails on incomplete types inside generated code,
    which reads like a generator bug.
    """
    prefix = dialect.cpp_class_prefix
    return f"""#include "{dialect.ir_dir}/{prefix}Types.h"

#include "{dialect.ir_dir}/{prefix}Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace {dialect.cpp_namespace};

#define GET_TYPEDEF_CLASSES
#include "{dialect.ir_dir}/{prefix}Types.cpp.inc"
"""


# -- ops -------------------------------------------------------------------


def _ops_h(dialect: DialectSpec, *, has_types: bool) -> str:
    """MLIR auto-attaches interfaces (bytecode, asm) to every op, and the
    generated ``.h.inc`` references them, so their headers must be in scope.
    """
    prefix = dialect.cpp_class_prefix
    guard = f"{prefix.upper()}_OPS_H"
    types_include = (
        f'#include "{dialect.ir_dir}/{prefix}Types.h"\n' if has_types else ""
    )
    return f"""#ifndef {guard}
#define {guard}

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "{dialect.ir_dir}/{prefix}Dialect.h"
{types_include}
#define GET_OP_CLASSES
#include "{dialect.ir_dir}/{prefix}Ops.h.inc"

#endif // {guard}
"""


def _ops_cpp(dialect: DialectSpec) -> str:
    prefix = dialect.cpp_class_prefix
    return f"""#include "{dialect.ir_dir}/{prefix}Ops.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace {dialect.cpp_namespace};

#define GET_OP_CLASSES
#include "{dialect.ir_dir}/{prefix}Ops.cpp.inc"
"""


# -- CAPI registration -----------------------------------------------------


def _capi_registration_cpp(dialect: DialectSpec) -> str:
    """A C entry point that registers and loads the dialect in one call.

    MLIR's own macro gives ``mlirGetDialectHandle__<ns>__()``; this adds
    ``<name>RegisterAndLoad(MlirContext)`` on top so a caller needs one
    ``ctypes`` call and no extension module. ``MlirContext`` is a
    single-pointer struct, so under the SysV C ABI it is passed exactly like a
    ``void *`` -- which is what lets Python hand over the raw pointer it pulls
    out of the bindings' context capsule.
    """
    prefix = dialect.cpp_class_prefix
    name = dialect.name
    return f"""// Auto-generated. Do not edit by hand.
//
// C-API registration for the {name} dialect. Build this into a SHARED library
// with the MLIR core symbols left undefined (resolved at dlopen time from the
// host's already-loaded MLIR), then from Python:
//
//     lib = ctypes.CDLL("lib{prefix}Dialect.so", mode=ctypes.RTLD_GLOBAL)
//     lib.{name}RegisterAndLoad(raw_mlir_context_ptr)
//
// where raw_mlir_context_ptr is the void* inside the bindings' Context capsule.

#include "mlir-c/IR.h"
#include "mlir/CAPI/Registration.h"

#include "{dialect.ir_dir}/{prefix}Dialect.h"

using namespace mlir;

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION({prefix}, {name}, {dialect.cpp_namespace}::{prefix}Dialect)

extern "C" void {name}RegisterAndLoad(MlirContext context) {{
  MlirDialectHandle handle = mlirGetDialectHandle__{name}__();
  mlirDialectHandleRegisterDialect(handle, context);
  mlirDialectHandleLoadDialect(handle, context);
}}
"""


def _capi_cmakelists(dialect: DialectSpec) -> str:
    """The loadable dialect, and the one file here that must not use CMake's
    obvious spelling.

    Not ``add_mlir_library``, and no MLIR in ``LINK_LIBS``. Both would link
    MLIR's static archives in and give the process a second copy, which is
    the failure the module docstring describes. It is worth being explicit
    about why the obvious spelling is wrong, because it fails in the two ways
    that are hardest to attribute: ``MLIRConfig.cmake`` does not export
    ``MLIR_LINK_MLIR_DYLIB`` to out-of-tree users, so even
    ``mlir_target_link_libraries`` quietly takes the static branch
    (llvm-project#197175, fixed after the pin we build against); and a second
    copy does not crash, it just makes ``isa<>`` false across the boundary.
    What is observed instead, if anything is, is a registration abort from a
    dialect neither copy agrees it owns.

    So the dialect's objects and the C entry point are linked into one shared
    library with MLIR left **undefined**, resolved at ``dlopen`` against the
    core already in the host process. Default visibility for the same reason:
    the symbols have to be mutually visible to a context created by somebody
    else's bindings.
    """
    prefix = dialect.cpp_class_prefix
    return f"""# Auto-generated. Do not edit by hand.
#
# Links no MLIR, on purpose. See the note in lib/Dialect/{prefix}/IR.

add_library({prefix}Dialect SHARED
  {prefix}Registration.cpp
  $<TARGET_OBJECTS:{prefix}DialectObjects>
)
set_target_properties({prefix}Dialect PROPERTIES
  CXX_VISIBILITY_PRESET default
  POSITION_INDEPENDENT_CODE ON
)

# Undefined MLIR symbols are the design, so say so to the linker.
# HandleLLVMOptions, which the top-level CMakeLists includes to get MLIR's
# compile settings, puts -Wl,-z,defs on every shared library. That is a good
# default and exactly wrong here: it rejects the link this library is
# supposed to produce. Overriding it is why this target is hand-rolled.
target_link_options({prefix}Dialect PRIVATE "LINKER:-z,undefs")
llvm_update_compile_flags({prefix}Dialect)
"""


# -- CMake -----------------------------------------------------------------


def _top_cmakelists(dialect: DialectSpec, *, has_shim: bool) -> str:
    prefix = dialect.cpp_class_prefix
    runtime = f"add_subdirectory(lib/Runtime/{prefix})\n" if has_shim else ""
    return f"""# Auto-generated. Do not edit by hand.
cmake_minimum_required(VERSION 3.20)
project({dialect.include_root}_project LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using MLIRConfig.cmake in: ${{MLIR_DIR}}")
message(STATUS "Using LLVMConfig.cmake in: ${{LLVM_DIR}}")

list(APPEND CMAKE_MODULE_PATH "${{MLIR_CMAKE_DIR}}")
list(APPEND CMAKE_MODULE_PATH "${{LLVM_CMAKE_DIR}}")

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${{LLVM_INCLUDE_DIRS}})
include_directories(${{MLIR_INCLUDE_DIRS}})
include_directories(${{CMAKE_CURRENT_SOURCE_DIR}}/include)
include_directories(${{CMAKE_CURRENT_BINARY_DIR}}/include)

add_subdirectory(include/{dialect.ir_dir})
add_subdirectory(lib/Dialect/{prefix}/IR)
add_subdirectory(lib/CAPI)
{runtime}"""


def _include_cmakelists(
    dialect: DialectSpec, *, has_types: bool, has_ops: bool
) -> str:
    """Runs mlir-tblgen over each ``.td``.

    ``add_public_tablegen_target`` is what makes the generated ``.inc`` a real
    dependency; without it the library can start compiling before tablegen has
    run.
    """
    prefix = dialect.cpp_class_prefix
    name = dialect.name
    lines = [
        f"set(LLVM_TARGET_DEFINITIONS {prefix}Dialect.td)",
        f"mlir_tablegen({prefix}Dialect.h.inc -gen-dialect-decls -dialect={name})",
        f"mlir_tablegen({prefix}Dialect.cpp.inc -gen-dialect-defs -dialect={name})",
        f"add_public_tablegen_target(MLIR{prefix}DialectIncGen)",
    ]
    if has_types:
        lines += [
            "",
            f"set(LLVM_TARGET_DEFINITIONS {prefix}Types.td)",
            f"mlir_tablegen({prefix}Types.h.inc -gen-typedef-decls -typedefs-dialect={name})",
            f"mlir_tablegen({prefix}Types.cpp.inc -gen-typedef-defs -typedefs-dialect={name})",
            f"add_public_tablegen_target(MLIR{prefix}TypesIncGen)",
        ]
    if has_ops:
        lines += [
            "",
            f"set(LLVM_TARGET_DEFINITIONS {prefix}Ops.td)",
            f"mlir_tablegen({prefix}Ops.h.inc -gen-op-decls)",
            f"mlir_tablegen({prefix}Ops.cpp.inc -gen-op-defs)",
            f"add_public_tablegen_target(MLIR{prefix}OpsIncGen)",
        ]
    return "\n".join(lines) + "\n"


def _lib_cmakelists(
    dialect: DialectSpec, *, has_types: bool, has_ops: bool
) -> str:
    """The dialect's own translation units, as objects rather than a library.

    They are compiled here and linked exactly once, into the shared object in
    ``lib/CAPI``. Making this a library of its own would invite linking MLIR
    into it, which is the one thing that must not happen -- see the note
    there. ``add_dependencies`` rather than ``DEPENDS``: without it the
    compiler can start before mlir-tblgen has written the ``.inc`` these
    include.
    """
    prefix = dialect.cpp_class_prefix
    sources = [f"{prefix}Dialect.cpp"]
    depends = [f"MLIR{prefix}DialectIncGen"]
    if has_types:
        sources.append(f"{prefix}Types.cpp")
        depends.append(f"MLIR{prefix}TypesIncGen")
    if has_ops:
        sources.append(f"{prefix}Ops.cpp")
        depends.append(f"MLIR{prefix}OpsIncGen")

    indent = "\n  "
    return f"""# Auto-generated. Do not edit by hand.

add_library({prefix}DialectObjects OBJECT
  {indent.join(sources)}
)
set_target_properties({prefix}DialectObjects PROPERTIES
  CXX_VISIBILITY_PRESET default
  POSITION_INDEPENDENT_CODE ON
)
add_dependencies({prefix}DialectObjects
  {indent.join(depends)}
)

# Takes MLIR's RTTI, exception and warning settings. add_mlir_library would
# have done this; a hand-rolled target has to ask. Skipping it builds and
# links cleanly and then fails at dlopen with an undefined
# `typeinfo for mlir::Dialect`, because MLIR is built -fno-rtti and emits
# none, while this object compiled with RTTI on and referenced it.
llvm_update_compile_flags({prefix}DialectObjects)
"""


def _runtime_cmakelists(dialect: DialectSpec) -> str:
    """Builds the shim SHARED so the ExecutionEngine can ``dlopen`` it.

    Default visibility because the JIT resolves ``_<symbol>`` through the
    process symbol table; hiding them would make the JIT fail to find the very
    functions this exists to provide.
    """
    prefix = dialect.cpp_class_prefix
    return f"""# Auto-generated. Do not edit by hand.

add_library({prefix}Shim SHARED {prefix}Shim.cpp)
set_target_properties({prefix}Shim PROPERTIES
  CXX_VISIBILITY_PRESET default
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories({prefix}Shim PUBLIC ${{CMAKE_CURRENT_SOURCE_DIR}})
target_link_libraries({prefix}Shim PUBLIC ${{CMAKE_DL_LIBS}})
"""
