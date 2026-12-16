# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate direct CUDA-Oxide device externs for a C-linkage CUDA API."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Iterable
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

import click
import yaml

from numbast.backends.registry import (
    BackendNotFoundError,
    MultipleBackendsError,
)
from numbast.provenance import params_the_user_set
from numbast.cuda_oxide_binding_model import CudaOxideBindingPlan
from numbast.cuda_oxide_renderer import (
    CudaOxideConstant,
    render_cuda_oxide_bindings as render_cuda_oxide_plan,
)
from numbast.errors import CudaOxideBindingError
from numbast.rust_types import (
    is_identifier,
    parse_cuda_oxide_type,
    rust_identifier,
)
from numbast.tools.config.cuda_oxide import CudaOxideConfig

MANIFEST_SCHEMA_VERSION = 1


def _package_version(package: str) -> str:
    source_root = Path(__file__).resolve().parents[4]
    version_file = source_root / "VERSION"
    if version_file.is_file() and (
        package == "numbast" or (source_root / package).is_dir()
    ):
        return f"{version_file.read_text(encoding='utf-8').strip()}+source"
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        chunk = source.read(1024 * 1024)
        while chunk:
            digest.update(chunk)
            chunk = source.read(1024 * 1024)
    return digest.hexdigest()


def _cuda_toolkit_version() -> str | None:
    candidates = []
    for name in ("CUDA_PATH", "CUDA_HOME"):
        value = os.environ.get(name)
        if value:
            candidates.append(Path(value))
    visited = set()
    for candidate in candidates:
        for root in (candidate, *list(candidate.parents)[:3]):
            if root in visited:
                continue
            visited.add(root)
            version_json = root / "version.json"
            if version_json.is_file():
                try:
                    contents = json.loads(
                        version_json.read_text(encoding="utf-8")
                    )
                    version = contents["cuda"]["version"]
                except (KeyError, OSError, TypeError, ValueError):
                    pass
                else:
                    return str(version)
            version_text = root / "version.txt"
            if version_text.is_file():
                try:
                    return version_text.read_text(encoding="utf-8").strip()
                except OSError:
                    pass
    return None


def _write_text_atomic(path: Path, contents: str):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            temporary.write(contents)
        # NamedTemporaryFile defaults to owner-only permissions. Generated
        # source and manifests are ordinary build artifacts and should remain
        # readable when copied into a package or checked into source control.
        os.chmod(temporary_path, 0o644)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def _parsed_constants(
    plan: CudaOxideBindingPlan, declarations: Iterable[Any]
) -> tuple[list[CudaOxideConstant], list[dict[str, str]]]:
    constants = []
    manifest_items = []
    for declaration in sorted(declarations, key=lambda item: item.qual_name):
        try:
            type_ = parse_cuda_oxide_type(declaration.type_)
            rust_type = plan.render_rust_type(type_)
            value = declaration.value_serialized
            if rust_type == "bool":
                value = "true" if value != "0" else "false"
            elif rust_type in {"f32", "f64"}:
                special = value.lower()
                if special in {"nan", "+nan", "-nan"}:
                    value = f"{rust_type}::NAN"
                elif special in {"+inf", "inf", "-inf"}:
                    sign = "-" if special.startswith("-") else ""
                    value = f"{sign}{rust_type}::INFINITY"
                elif not any(char in value.lower() for char in ".e"):
                    value += ".0"
        except ValueError as error:
            raise CudaOxideBindingError(
                [f"global constant {declaration.qual_name!r}: {error}"]
            ) from error
        constants.append(CudaOxideConstant(declaration.name, rust_type, value))
        manifest_items.append(
            {
                "name": declaration.name,
                "qualified_name": declaration.qual_name,
                "rust_type": rust_type,
                "value": value,
                "source": "declaration",
            }
        )
    return constants, manifest_items


def render_cuda_oxide_bindings(
    plan: CudaOxideBindingPlan,
    config_path: str | None = None,
    constant_decls: Iterable[Any] = (),
) -> tuple[str, list[dict[str, str]]]:
    """Render parsed declarations as an includable Rust module."""

    source_constants, source_manifest = _parsed_constants(plan, constant_decls)
    rendered = render_cuda_oxide_plan(plan, source_constants)
    lines = rendered.splitlines()
    lines.insert(2, f"// Source config: {config_path or '<programmatic>'}")

    parsed_constants = [
        {
            "name": name,
            "rust_type": (
                rust_identifier(enum.name)
                if enum.name
                else enum.rust_underlying_type
            ),
            "value": value,
            "source": "enum",
        }
        for enum in plan.enums
        for name, value in enum.enumerators
    ]
    return "\n".join(lines) + "\n", [*parsed_constants, *source_manifest]


def _read_symbol_inventory(path: str) -> set[str]:
    symbols = set()
    diagnostics = []
    with open(path, encoding="utf-8") as inventory:
        for line_number, raw_line in enumerate(inventory, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            candidate = line.split()[-1]
            if is_identifier(candidate):
                symbols.add(candidate)
            else:
                diagnostics.append(
                    f"symbol inventory line {line_number} has invalid C symbol "
                    f"{candidate!r}"
                )
    if diagnostics:
        raise CudaOxideBindingError(diagnostics)
    return symbols


def verify_symbol_inventory(
    plan: CudaOxideBindingPlan, path: str
) -> dict[str, Any]:
    """Require exact parity with a curated nm-style API symbol inventory."""

    available = _read_symbol_inventory(path)
    expected = {function.native_name for function in plan.functions}
    missing = sorted(expected - available)
    unexpected = sorted(available - expected)
    diagnostics = []
    if missing:
        preview = ", ".join(missing[:20])
        suffix = " ..." if len(missing) > 20 else ""
        diagnostics.append(
            f"LTOIR symbol inventory is missing {len(missing)} generated "
            f"symbol(s): {preview}{suffix}"
        )
    if unexpected:
        preview = ", ".join(unexpected[:20])
        suffix = " ..." if len(unexpected) > 20 else ""
        diagnostics.append(
            f"LTOIR symbol inventory contains {len(unexpected)} ungenerated "
            f"symbol(s): {preview}{suffix}; provide the selected public API inventory"
        )
    if diagnostics:
        raise CudaOxideBindingError(diagnostics)
    return {
        "status": "verified",
        "path": path,
        "sha256": _sha256(path),
        "required_symbol_count": len(expected),
        "available_symbol_count": len(available),
        "missing_symbols": [],
        "unexpected_symbols": [],
    }


def _type_manifest(plan: CudaOxideBindingPlan) -> dict[str, Any]:
    return {
        "cuda_abi_aliases": [
            {
                "name": name,
                "rust_type": values[0],
                "size": values[1],
                "alignment": values[2],
            }
            for name, values in sorted(plan.cuda_aliases.items())
        ],
        "enums": [asdict(item) for item in plan.enums],
        "records": [asdict(item) for item in plan.structs],
        "typedefs": [
            {"name": item.name, "underlying": item.underlying.manifest_dict()}
            for item in plan.type_aliases
        ],
    }


def make_manifest(
    plan: CudaOxideBindingPlan,
    config: CudaOxideConfig,
    rust_output: str,
    constants: list[dict[str, str]],
    config_path: str | None = None,
    *,
    run_format: bool = True,
) -> dict[str, Any]:
    symbols = []
    for function in plan.functions:
        symbols.append(
            {
                "native_name": function.native_name,
                "public_name": function.public_name,
                "rust_name": rust_identifier(function.public_name),
                "execution_space": function.execution_space,
                "return_type": {
                    "c": function.return_type.manifest_dict(),
                    "rust": plan.render_rust_type(function.return_type),
                },
                "parameters": [
                    {
                        "c_name": parameter.c_name,
                        "rust_name": parameter.rust_name,
                        "c_type": parameter.type_.manifest_dict(),
                        "rust_type": plan.render_rust_type(parameter.type_),
                    }
                    for parameter in function.parameters
                ],
            }
        )

    source_paths = sorted({config.entry_point, *config.retain_list})
    architecture = config.gpu_arch_number
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "backend": "cuda-oxide",
        "library": {"name": config.name, "version": config.version},
        "generator": {
            "name": "numbast-cuda-oxide",
            "numbast_version": _package_version("numbast"),
            "ast_canopy_version": _package_version("ast_canopy"),
            "cuda_toolkit_version": _cuda_toolkit_version(),
            "generation_command": (
                [
                    "numbast-cuda-oxide",
                    "--cfg-path",
                    config_path,
                    "--output-dir",
                    str(Path(rust_output).parent),
                    *([] if run_format else ["--run-format", "false"]),
                ]
                if config_path is not None
                else None
            ),
        },
        "target": {"gpu_arch": config.gpu_arch[0], "abi": "nvptx64-c"},
        "compatibility": {
            "cuda_oxide_nvvm_dialect": (
                "modern-opaque-pointer"
                if architecture >= 100
                else "legacy-llvm-7"
            ),
        },
        "source": {
            "config": config_path,
            "config_sha256": (
                _sha256(config_path)
                if config_path is not None and os.path.isfile(config_path)
                else None
            ),
            "entry_point": config.entry_point,
            "retained_files": list(config.retain_list),
            "clang_include_paths": list(config.clang_includes_paths),
            "predefined_macros": list(config.parser_defines),
            "parser": {
                "bypass_parse_errors": config.bypass_parse_error,
                "clang_binary": config.clang_binary,
            },
            "headers": [
                {"path": path, "sha256": _sha256(path)} for path in source_paths
            ],
        },
        "artifacts": {
            "rust_module": rust_output,
            "ltoir_inputs": list(config.ltoir_inputs),
            "ltoir": [
                {
                    "path": path,
                    **(
                        {"status": "present", "sha256": _sha256(path)}
                        if os.path.isfile(path)
                        else {"status": "not-found-at-generation"}
                    ),
                }
                for path in config.ltoir_inputs
            ],
        },
        "symbols": symbols,
        "types": _type_manifest(plan),
        "constants": constants,
        "excluded_declarations": plan.exclusions,
        "counts": {
            "generated_symbols": len(symbols),
            "excluded_declarations": len(plan.exclusions),
        },
    }
    if config.symbol_inventory:
        manifest["symbol_verification"] = verify_symbol_inventory(
            plan, config.symbol_inventory
        )
    else:
        manifest["symbol_verification"] = {
            "status": "not-requested",
            "hint": "Set CUDA Oxide.Symbol Inventory to an nm-style LTOIR symbol list.",
        }
    return manifest


def _rustfmt_source(source: str) -> str:
    rustfmt = shutil.which("rustfmt")
    if rustfmt is None:
        warnings.warn("rustfmt is not on PATH. Formatting skipped.")
        return source

    result = subprocess.run(
        [rustfmt, "--edition", "2024", "--emit", "stdout"],
        input=source,
        capture_output=True,
        encoding="utf-8",
    )
    if result.returncode:
        details = result.stderr.strip() or f"exit code {result.returncode}"
        raise CudaOxideBindingError([f"rustfmt failed: {details}"])
    return result.stdout


def generate_cuda_oxide_bindings(
    config: CudaOxideConfig,
    output_dir: str | os.PathLike[str],
    config_path: str | None = None,
    declarations: Any | None = None,
    *,
    run_format: bool = False,
) -> tuple[str, str]:
    """Parse, model, render, and write Rust bindings plus their manifest."""

    if declarations is None:
        from ast_canopy import parse_declarations_from_source

        declarations = parse_declarations_from_source(
            os.path.abspath(config.entry_point),
            [os.path.abspath(path) for path in config.retain_list],
            compute_capability=config.gpu_arch[0],
            additional_includes=config.clang_includes_paths,
            defines=config.parser_defines,
            bypass_parse_error=config.bypass_parse_error,
            clang_binary=config.clang_binary,
        )

    plan = CudaOxideBindingPlan.from_declarations(declarations, config)
    rendered, constants = render_cuda_oxide_bindings(
        plan,
        config_path,
        constant_decls=getattr(declarations, "global_constants", ()),
    )

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_name = config.output_name or f"{Path(config.entry_point).stem}.rs"
    rust_path = output_directory / output_name
    manifest_path = output_directory / config.manifest_name
    manifest = make_manifest(
        plan,
        config,
        str(rust_path),
        constants,
        config_path=config_path,
        run_format=run_format,
    )

    if run_format:
        rendered = _rustfmt_source(rendered)
    _write_text_atomic(rust_path, rendered)
    _write_text_atomic(
        manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return str(rust_path), str(manifest_path)


@click.command()
@click.pass_context
@click.option(
    "--cfg-path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, readable=True),
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(file_okay=False, writable=True),
)
@click.option(
    "-fmt",
    "--run-format",
    type=bool,
    default=True,
    show_default=True,
    help="Format generated Rust with rustfmt.",
)
@click.option(
    "-noraise",
    "--bypass-parse-error",
    type=bool,
    default=False,
    help="Override CUDA Oxide.Bypass Parse Errors when explicitly supplied.",
)
def cuda_oxide_binding_generator(
    ctx,
    cfg_path: str,
    output_dir: str,
    run_format: bool,
    bypass_parse_error: bool,
):
    """Generate direct Rust device bindings and a versioned link manifest."""

    try:
        config = CudaOxideConfig.from_yaml_path(cfg_path)
        if "bypass_parse_error" in params_the_user_set(ctx):
            config.bypass_parse_error = bypass_parse_error
        rust_path, manifest_path = generate_cuda_oxide_bindings(
            config, output_dir, config_path=cfg_path, run_format=run_format
        )
    except (
        CudaOxideBindingError,
        BackendNotFoundError,
        MultipleBackendsError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"Generated CUDA-Oxide bindings: {rust_path}")
    click.echo(f"Generated CUDA-Oxide manifest: {manifest_path}")


# The backend registry resolves a module exposing this common command name.
static_binding_generator = cuda_oxide_binding_generator


if __name__ == "__main__":
    cuda_oxide_binding_generator()
