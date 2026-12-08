#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import sys
from pathlib import Path


MLIR_PREFIX = "numbast/src/numbast/experimental/mlir/"
TABLEGEN_PREFIX = "numbast/src/numbast/backends/tablegen/"

RELEASE_METADATA_PATHS = {
    "VERSION",
    "docs/versions.json",
    "docs/nv-versions.json",
}

ALL_TEST_PATHS = RELEASE_METADATA_PATHS | {
    "numbast/src/numbast/__init__.py",
    "numbast/src/numbast/tools/static_binding_generator.py",
    "numbast/src/numbast/tools/config/shared.py",
    "numbast/src/numbast/tools/static_binding_generator.schema.yaml",
    "numbast/src/numbast/tools/tests/test_mlir_backend_routing.py",
    "numbast/src/numbast/__main__.py",
    "numbast/src/numbast/cli.py",
    "numbast/pyproject.toml",
}

ALL_TEST_PREFIXES = (
    ".github/workflows/",
    "ci/",
)


# TableGen consumes parsed declarations and the shared curation and model.
TABLEGEN_DEPENDENCY_PATHS = {
    "numbast/src/numbast/backends/__init__.py",
    "numbast/src/numbast/curate.py",
    "numbast/src/numbast/intent_defs.py",
    "numbast/src/numbast/model.py",
    "numbast/src/numbast/name_policy.py",
    "numbast/src/numbast/tools/__init__.py",
    "numbast/src/numbast/tools/config/__init__.py",
    "numbast/src/numbast/tools/yaml_tags.py",
}

TABLEGEN_DEPENDENCY_PREFIXES = ("ast_canopy/", "conda/")


def classify_paths(paths: list[str]) -> tuple[bool, bool, bool]:
    run_numba_cuda_tests = False
    run_mlir_tests = False
    run_tablegen_tests = False

    for raw_path in paths:
        path = raw_path.strip()
        if not path:
            continue

        if path.startswith(MLIR_PREFIX):
            run_mlir_tests = True
        elif path.startswith(TABLEGEN_PREFIX):
            run_tablegen_tests = True
        elif path in ALL_TEST_PATHS or path.startswith(ALL_TEST_PREFIXES):
            run_numba_cuda_tests = True
            run_mlir_tests = True
            run_tablegen_tests = True
        else:
            run_numba_cuda_tests = True
            if path in TABLEGEN_DEPENDENCY_PATHS or path.startswith(
                TABLEGEN_DEPENDENCY_PREFIXES
            ):
                run_tablegen_tests = True

    if not any((run_numba_cuda_tests, run_mlir_tests, run_tablegen_tests)):
        return True, True, True

    return run_numba_cuda_tests, run_mlir_tests, run_tablegen_tests


def main() -> int:
    flags = zip(
        ("run_numba_cuda_tests", "run_mlir_tests", "run_tablegen_tests"),
        classify_paths(sys.stdin.read().splitlines()),
    )
    output = "".join(
        f"{name}={str(enabled).lower()}\n" for name, enabled in flags
    )
    print(output, end="")
    if output_path := os.environ.get("GITHUB_OUTPUT"):
        with Path(output_path).open("a", encoding="utf-8") as output_file:
            output_file.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
