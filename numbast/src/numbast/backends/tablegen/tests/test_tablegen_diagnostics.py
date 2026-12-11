# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analysis refusing to plan a dialect that would fail at registration.

The expected output in ``expected/`` covers what this backend emits. It cannot
cover what it declines to emit, which is what these tests are for.

The refusal happens while collecting the type vocabulary rather than while
rendering it, so there is no point at which a caller holds a model it cannot
legally emit.
"""

from types import SimpleNamespace

import pytest

from numbast.backends.tablegen import TableGenOptions
from numbast.backends.tablegen.model import OpSpec, TypeSpec
from numbast.backends.tablegen.plan import (
    DuplicateOpNameError,
    DuplicateTypeMnemonicError,
    _reject_duplicate_ops,
    _reject_duplicate_records,
    _resolve_op,
    collect_types,
)
from numbast.backends.tablegen.type_mapper import (
    DuplicateRecordNameError,
    TypeMapper,
)

OPTIONS = TableGenOptions(dialect_name="acme", cpp_class_prefix="Acme")


def _record(name: str, qual_name: str = ""):
    """A record declaration with no fields, under a given qualified name."""
    return SimpleNamespace(
        name=name,
        qual_name=qual_name or name,
        fields=[],
        nested_records=[],
        is_union=False,
    )


def _field(spelling: str):
    """A field's type, reduced to the spelling the walk reads."""
    return SimpleNamespace(name=spelling)


def _mapper_with(**structs) -> TypeMapper:
    """A mapper carrying ``{c_name: record_name}`` and nothing else."""
    mapper = TypeMapper("Acme")
    mapper.structs.update(structs)
    return mapper


def test_records_differing_only_in_case_are_refused():
    """Two record names differing only in case claim one mnemonic.

    A struct's mnemonic is its record name lowered, so ``DevResource`` and
    ``Devresource`` both ask for ``devresource``. Two spellings of one word is
    the form this takes in practice, whether the header declares both or
    prefix-stripping brings them together. TableGen keys types on the C++ name
    and accepts the pair, the library links, and the process then dies when the
    dialect is registered with ``Dialect Type with name ... is already
    registered``. Generation is the last point at which this can be reported
    against the declarations that caused it.
    """
    mapper = _mapper_with(
        AcmeDevResource_st="DevResource",
        AcmeDevResource_anon="Devresource",
    )

    with pytest.raises(DuplicateTypeMnemonicError) as excinfo:
        collect_types(OPTIONS, mapper)

    # The message has to name both culprits. The mnemonic alone sends the
    # reader hunting through a hundred-odd TypeDefs for which two collided.
    message = str(excinfo.value)
    assert "'devresource'" in message
    assert "DevResource" in message and "Devresource" in message


def test_distinct_record_names_are_accepted():
    """The control: one case change makes the same pair legal."""
    mapper = _mapper_with(
        AcmeDevResource_st="DevResource",
        AcmeDevResource_anon="DevResourceAnon",
    )

    mnemonics = [t.mnemonic for t in collect_types(OPTIONS, mapper)]
    assert "devresource" in mnemonics
    assert "devresourceanon" in mnemonics


def test_two_records_claiming_one_name_are_refused():
    """Lossy naming can send two declarations to one TableGen record.

    ``AcmeDesc_st`` and ``AcmeDesc`` differ in C and not after the ``_st``
    suffix is stripped. The recursion guard is keyed on the declaration, so
    the second is not mistaken for the first coming round again -- which is
    what makes this reachable, and what makes it reportable while both
    declarations are still in hand.
    """
    mapper = TypeMapper("Acme", struct_prefixes=["Acme"])

    mapper.model_record(_record("AcmeDesc_st"))
    with pytest.raises(DuplicateRecordNameError) as excinfo:
        mapper.model_record(_record("AcmeDesc"))

    # Both source declarations, not just the name they fought over.
    message = str(excinfo.value)
    assert "Acme_DescType" in message
    assert "AcmeDesc_st" in message and "'AcmeDesc'" in message


def test_one_record_reached_twice_is_modelled_once():
    """The control, and the reason the guard exists at all.

    A record reachable from two different fields is still one declaration,
    and keying on identity rather than on the generated name must not turn
    the second visit into a collision.
    """
    mapper = TypeMapper("Acme", struct_prefixes=["Acme"])
    desc = _record("AcmeDesc_st")

    assert mapper.model_record(desc) == "Acme_DescType"
    assert mapper.model_record(desc) == "Acme_DescType"
    assert mapper.structs == {"AcmeDesc_st": "Desc"}


def test_a_derived_name_landing_on_a_real_record_is_refused():
    """The by-value suffix can collide with a record the header names.

    ``cuda.h`` declares both ``CUlaunchAttribute`` and
    ``CUlaunchAttributeValue``, so the value variant of the first is spelled
    the same as the second. The mnemonic guard does not see it --
    ``launchattribute_value`` and ``launchattributevalue`` differ -- and
    TableGen would reject the duplicate ``def`` without naming either C
    declaration.
    """
    types = [
        TypeSpec(
            record="LaunchAttributeValue",
            mnemonic="launchattributevalue",
            summary="CUlaunchAttributeValue_st (union)",
            kind="record",
        ),
        TypeSpec(
            record="LaunchAttributeValue",
            mnemonic="launchattribute_value",
            summary="CUlaunchAttribute_st passed by value",
            kind="record_value",
        ),
    ]

    with pytest.raises(DuplicateRecordNameError) as excinfo:
        _reject_duplicate_records(types)

    # Both C declarations, since the record name is what they share.
    message = str(excinfo.value)
    assert "CUlaunchAttributeValue_st (union)" in message
    assert "CUlaunchAttribute_st passed by value" in message


def test_a_record_behind_two_pointers_is_still_declared():
    """A field reaches a record through any number of pointers.

    ``map()`` recognises one level and calls anything deeper a plain opaque
    pointer, so without the walk peeling the rest the record disappears from
    the dialect, and so does everything reachable only through it --
    silently, which is what makes it worth a test.
    """
    slot = _record("AcmeStoreSlot_st")
    store = _record("AcmeStore_st")
    store.fields = [
        SimpleNamespace(name="slots", type_=_field("AcmeStoreSlot_st *"))
    ]
    args = _record("AcmeStoreArgs_st")
    args.fields = [
        SimpleNamespace(name="store_out", type_=_field("AcmeStore_st * *"))
    ]

    records = {
        "AcmeStoreArgs_st": args,
        "AcmeStore_st": store,
        "AcmeStoreSlot_st": slot,
    }

    # The contrast, and the reason this is not vacuous: naming the spelling
    # is still the floor and still declares nothing. Only the walk recovers
    # the record, because only the walk is looking for one.
    naming = TypeMapper("Acme", struct_prefixes=["Acme"], records=records)
    assert naming.map("AcmeStore_st * *") == "Acme_PtrType"
    assert naming.structs == {}

    mapper = TypeMapper("Acme", struct_prefixes=["Acme"], records=records)
    mapper.model_record(args)

    assert mapper.structs == {
        "AcmeStoreArgs_st": "StoreArgs",
        "AcmeStore_st": "Store",
        "AcmeStoreSlot_st": "StoreSlot",
    }


def _plan(c_symbol: str, params, ret: str):
    """A curated entry point, reduced to what op resolution reads."""
    return SimpleNamespace(
        c_symbol=c_symbol,
        exposed_name=c_symbol,
        argument_intents={},
        decl=SimpleNamespace(
            name=c_symbol,
            params=[SimpleNamespace(name=n) for n, _ in params],
            param_types=[
                SimpleNamespace(unqualified_non_ref_type_name=t)
                for _, t in params
            ],
            return_type=SimpleNamespace(unqualified_non_ref_type_name=ret),
        ),
    )


def test_a_return_value_gets_a_name_even_when_the_nice_ones_are_taken():
    """The candidate list is a preference, not the whole supply.

    ``int f(int ret, int ret_code, int value_, int out)`` returning a value
    exhausts every candidate -- ``result`` is reserved -- and the generator
    used to raise a bare StopIteration, stopping dialect generation without
    naming the function or the collision.
    """
    plan = _plan(
        "acmeCrowded",
        [
            ("ret", "int"),
            ("ret_code", "int"),
            ("value_", "int"),
            ("out", "int"),
        ],
        ret="int",
    )
    mapper = TypeMapper("Acme", struct_prefixes=["Acme"])

    op = _resolve_op(plan, OPTIONS, mapper, None)

    (result,) = op.results
    assert result.name not in {p.name for p in plan.decl.params}
    assert result.name != "result"  # reserved for the status result
    assert result.type_ref == "I32"


def test_two_ops_claiming_one_name_are_refused():
    """The op counterpart of the guard the type vocabulary already had."""
    shared = OpSpec(
        record="StreamCreate",
        mnemonic="stream.create",
        operands=(),
        results=(),
        shim="_acmeStreamCreate",
    )
    other = OpSpec(
        record="StreamCreate",
        mnemonic="stream.create",
        operands=(),
        results=(),
        shim="_acmeStream_Create",
    )

    with pytest.raises(DuplicateOpNameError) as excinfo:
        _reject_duplicate_ops([shared, other])

    # The shims, since they are the only part that still names the C function.
    message = str(excinfo.value)
    assert "_acmeStreamCreate" in message and "_acmeStream_Create" in message
