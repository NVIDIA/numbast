# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a header declares besides its functions, indexed by name.

One entry per declaration kind, mapping every name the dialect might see to
the ``ast_canopy`` declaration behind it. Carrying the declaration rather
than facts extracted from it is deliberate: each extracted fact is a
separate decision about what analysis will ever need, and every one of them
that turns out to be wrong costs a change here, a change to the mapper's
constructor, and a change to everything in between. The declaration is
already parsed, so holding it costs nothing and settles the question.

A name can reach the same declaration twice. A library's public vocabulary
lives in its typedefs -- ``CUresult`` is the name signatures use and
``CUresult_enum`` is the tag that carries the enumerators -- and a signature
may use either, so both are indexed to the one declaration.
"""

from numbast.backends.tablegen.typedefs import typedef_facts

__all__ = ["header_facts"]


def header_facts(decls):
    """Index ``decls`` by the names a signature can refer to them by.

    Returns the keyword arguments :func:`plan_dialect` takes, so the usual
    call is ``plan_dialect(plans, options, **header_facts(decls))``.
    """
    typedefs = typedef_facts(decls)
    return {
        # Only the tag: a record's public name is not interchangeable with
        # it the way an enum's is. Indexing both would make a signature that
        # names the typedef resolve to a modelled record where today it
        # reaches the opaque floor, which is a change to the dialect rather
        # than to how this is stored.
        "records": {s.name: s for s in decls.structs if s.name},
        "enums": _indexed_by_every_name(decls.enums, typedefs),
        "typedefs": typedefs,
    }


def _indexed_by_every_name(declarations, typedefs) -> dict:
    """Index each declaration under its tag and its public typedef name."""
    indexed = {}
    for declaration in declarations:
        if not declaration.name:
            continue
        indexed[declaration.name] = declaration
        public = typedefs.public(declaration.name)
        # setdefault: a tag is more specific than a typedef pointing at it,
        # so a name that is both keeps the declaration that owns it.
        indexed.setdefault(public, declaration)
    return indexed
