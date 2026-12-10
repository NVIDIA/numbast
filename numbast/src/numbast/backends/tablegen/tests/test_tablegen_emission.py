# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exactly what goes in, exactly what comes out.

``driverlike.h`` is the input and ``expected/`` is the output, compared
verbatim. Every construct in the header exists to produce something specific in
the expected files, so the two read as one document: a reviewer can see the
dialect this backend generates rather than infer it from assertions about
fragments.

The path is end to end and shares nothing with the Numba backends downstream of
parsing: header -> ast_canopy -> numbast.curate -> TableGen.

Regenerating
------------
``NUMBAST_REGEN_EXPECTED=1 pytest <this file>`` rewrites ``expected/`` from the
current renderers and passes. Read the resulting diff before committing it --
it is the entire behavioural change of whatever you just edited.
"""

import os

import pytest

from ast_canopy import parse_declarations_from_source

from numbast.backends.tablegen import (
    OutParamPolicy,
    TableGenOptions,
    header_facts,
    plan_dialect,
    render_dialect_tree,
)
from numbast.curate import plan_functions

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = os.path.join(HERE, "driverlike.h")
EXPECTED = os.path.join(HERE, "expected")

REGEN = bool(os.environ.get("NUMBAST_REGEN_EXPECTED"))

#: The recipe the expected output was generated from. Kept here rather than in
#: a fixture so it reads as the YAML it stands in for.
OPTIONS = TableGenOptions(
    dialect_name="acme",
    cpp_class_prefix="Acme",
    handle_prefix="Acme",
    struct_prefixes=["Acme"],
    status_type="AcmeResult",
    out_param_policy=OutParamPolicy.EXPLICIT,
)

#: Which parameters are results rather than operands. Declared per entry
#: point, keyed by C symbol, in the same shape the Numba backends read
#: ``Function Argument Intents`` in. Nothing is inferred: the direction of a
#: parameter decides whether the lowering allocas a slot for it.
ARGUMENT_INTENTS = {
    "acmeStreamCreate": {"phStream": "out_return"},
    "acmeDeviceGetCount": {"count": "out_return"},
    "acmeStreamOpenHandle": {"phStream": "out_return"},
}


@pytest.fixture(scope="module")
def decls():
    return parse_declarations_from_source(HEADER, [HEADER], "sm_80")


#: Every file the backend writes, in the layout it writes them in. Listed
#: rather than derived so that a file appearing or disappearing is a diff in
#: this test, not a silently larger ``expected/``.
EXPECTED_FILES = (
    "CMakeLists.txt",
    "include/acme_dialect/Dialect/Acme/IR/AcmeDialect.h",
    "include/acme_dialect/Dialect/Acme/IR/AcmeDialect.td",
    "include/acme_dialect/Dialect/Acme/IR/AcmeOps.h",
    "include/acme_dialect/Dialect/Acme/IR/AcmeOps.td",
    "include/acme_dialect/Dialect/Acme/IR/AcmeTypes.h",
    "include/acme_dialect/Dialect/Acme/IR/AcmeTypes.td",
    "include/acme_dialect/Dialect/Acme/IR/CMakeLists.txt",
    "lib/CAPI/AcmeRegistration.cpp",
    "lib/CAPI/CMakeLists.txt",
    "lib/Dialect/Acme/IR/AcmeDialect.cpp",
    "lib/Dialect/Acme/IR/AcmeOps.cpp",
    "lib/Dialect/Acme/IR/AcmeTypes.cpp",
    "lib/Dialect/Acme/IR/CMakeLists.txt",
)


@pytest.fixture(scope="module")
def generated(decls):
    """The dialect this backend emits for ``driverlike.h``, by path."""
    facts = header_facts(decls)
    plans = plan_functions(
        decls.functions,
        header_path=HEADER,
        prefix_removal=["acme"],
        argument_intents=ARGUMENT_INTENTS,
        # A host C API has no __device__ functions; see TableGenOptions.
        skip_non_device=False,
    )

    return render_dialect_tree(plan_dialect(plans, OPTIONS, **facts))


@pytest.mark.parametrize("filename", EXPECTED_FILES)
def test_emission_matches_expected(generated, filename):
    path = os.path.join(EXPECTED, filename)
    actual = generated[filename]

    if REGEN:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            handle.write(actual)
        return

    with open(path) as handle:
        assert actual == handle.read()


def test_nothing_is_emitted_that_expected_does_not_show(generated):
    """``expected/`` is the whole output, not a sample of it."""
    assert sorted(generated) == sorted(EXPECTED_FILES)


def test_curation_supplies_the_exposed_names(decls):
    """The exposed names in the expected output are not this backend's work.

    They come from the curation the Numba backends already use, which is the
    architectural claim of this backend: everything upstream of emission is
    shared.
    """
    plans = plan_functions(
        decls.functions,
        header_path=HEADER,
        prefix_removal=["acme"],
        skip_non_device=False,
    )
    by_symbol = {p.c_symbol: p.exposed_name for p in plans}
    assert by_symbol["acmeStreamCreate"] == "StreamCreate"
    assert by_symbol["acmeVersion"] == "Version"
