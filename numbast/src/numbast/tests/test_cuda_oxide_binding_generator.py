# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from numbast.cli import static_binding_generator
from numbast.cuda_oxide_binding_model import CudaOxideBindingPlan
from numbast.errors import CudaOxideBindingError
from numbast.tools.config.cuda_oxide import CudaOxideConfig
from numbast.tools.cuda_oxide_binding_generator import (
    _write_text_atomic,
    generate_cuda_oxide_bindings,
    render_cuda_oxide_bindings,
    verify_symbol_inventory,
)


class FakeType:
    def __init__(self, name, left_reference=False, right_reference=False):
        self.name = name
        self._left_reference = left_reference
        self._right_reference = right_reference

    def is_left_reference(self):
        return self._left_reference

    def is_right_reference(self):
        return self._right_reference


def function(
    name,
    return_type,
    params=(),
    execution_space="device",
    c_linkage=True,
    variadic=False,
):
    return SimpleNamespace(
        name=name,
        return_type=FakeType(return_type),
        params=[
            SimpleNamespace(name=param_name, type_=FakeType(param_type))
            for param_name, param_type in params
        ],
        exec_space=f"execution_space.{execution_space}",
        is_c_linkage=c_linkage,
        is_variadic=variadic,
        mangled_name=name if c_linkage else f"_Z{len(name)}{name}",
    )


def declarations(**overrides):
    values = {
        "functions": [],
        "function_templates": [],
        "class_templates": [],
        "typedefs": [],
        "enums": [],
        "structs": [],
        "global_constants": [],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def config(tmp_path):
    header = tmp_path / "device_api.h"
    header.write_text("// fixture\n", encoding="utf-8")
    return CudaOxideConfig(
        {
            "Name": "Round 1 fixture",
            "Version": 1,
            "Entry Point": str(header),
            "GPU Arch": ["sm_90"],
            "File List": [str(header)],
            "Backend": "cuda-oxide",
            "API Prefix Removal": {"Function": ["library_"]},
            "CUDA Oxide": {
                "Output Name": "bindings.rs",
                "LTOIR Inputs": ["libdevice_api.ltoir"],
                "Manifest Name": "bindings.manifest.json",
            },
        }
    )


def test_cuda_vector_storage_preserves_alignment(config):
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(
            functions=[
                function(
                    "library_vector",
                    "void",
                    (("values", "const double2 *"),),
                )
            ]
        ),
        config,
    )
    rendered, _ = render_cuda_oxide_bindings(plan)
    assert "pub type double2 = [u128; 1];" in rendered
    assert "core::mem::align_of::<double2>()" in rendered


def test_small_value_abi_requires_modern_target(config):
    parsed = declarations(
        functions=[
            function("library_half", "__half", (("value", "__half"),)),
            function(
                "library_bfloat",
                "__nv_bfloat16",
                (("value", "__nv_bfloat16"),),
            ),
        ]
    )
    with pytest.raises(CudaOxideBindingError, match=r"sm_100\+"):
        CudaOxideBindingPlan.from_declarations(parsed, config)

    modern_raw = copy.deepcopy(config.raw_config)
    modern_raw["GPU Arch"] = ["sm_100"]
    modern = CudaOxideConfig(modern_raw)
    modern_plan = CudaOxideBindingPlan.from_declarations(parsed, modern)
    assert modern_plan.cuda_aliases["__half"] == ("f16", 2, 2)
    rendered, _ = render_cuda_oxide_bindings(modern_plan)
    assert "pub type __half = f16;" in rendered


def test_generates_golden_rust_and_manifest_without_numba(config, tmp_path):
    template = SimpleNamespace(function=SimpleNamespace(name="cxx_template"))
    parsed = declarations(
        functions=[
            function(
                "library_copy",
                "team_t",
                (("in", "const float *"), ("output", "int *const *")),
            ),
            function("host_only", "void", execution_space="host"),
        ],
        function_templates=[template],
        typedefs=[
            SimpleNamespace(name="team_t", underlying_type=FakeType("int"))
        ],
        global_constants=[
            SimpleNamespace(
                name="TEAM_WORLD",
                qual_name="TEAM_WORLD",
                type_=FakeType("const team_t"),
                value_serialized="0",
            )
        ],
    )

    rust_path, manifest_path = generate_cuda_oxide_bindings(
        config, tmp_path, declarations=parsed
    )
    rendered = Path(rust_path).read_text(encoding="utf-8")
    golden_path = (
        Path(__file__).with_name("data") / "c_device_round1.expected.rs"
    )
    assert rendered == golden_path.read_text(encoding="utf-8")
    assert "shim" not in rendered.lower()

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["target"] == {"abi": "nvptx64-c", "gpu_arch": "sm_90"}
    assert "cuda_toolkit_version" in manifest["generator"]
    assert manifest["generator"]["generation_command"] is None
    assert manifest["artifacts"]["ltoir_inputs"] == ["libdevice_api.ltoir"]
    assert [item["native_name"] for item in manifest["symbols"]] == [
        "library_copy"
    ]
    assert manifest["symbols"][0]["public_name"] == "copy"
    assert manifest["symbols"][0]["return_type"]["rust"] == "team_t"
    assert [item["name"] for item in manifest["types"]["typedefs"]] == [
        "team_t"
    ]
    assert manifest["constants"] == [
        {
            "name": "TEAM_WORLD",
            "qualified_name": "TEAM_WORLD",
            "rust_type": "team_t",
            "value": "0",
            "source": "declaration",
        }
    ]
    assert manifest["symbols"][0]["rust_name"] == "copy"
    assert manifest["symbols"][0]["parameters"][0]["rust_type"] == (
        "*const f32"
    )
    assert {item["reason"] for item in manifest["excluded_declarations"]} == {
        "execution-space:host",
        "round-1-c-api-only",
    }


@pytest.mark.parametrize(
    ("bad_function", "message"),
    [
        (function("cpp", "int", c_linkage=False), "does not have C linkage"),
        (function("variadic", "int", variadic=True), "variadic"),
        (function("unknown", "mystery_t"), "unsupported C ABI type"),
        (
            function("vector", "void", (("value", "double2"),)),
            "only supports it behind a pointer",
        ),
    ],
)
def test_strictly_rejects_out_of_contract_device_declarations(
    config, bad_function, message
):
    with pytest.raises(CudaOxideBindingError, match=message):
        CudaOxideBindingPlan.from_declarations(
            declarations(functions=[bad_function]), config
        )


def test_requires_new_ast_canopy_linkage_metadata(config):
    candidate = function("old_ast", "int")
    del candidate.is_c_linkage
    with pytest.raises(CudaOxideBindingError, match="Function.is_c_linkage"):
        CudaOxideBindingPlan.from_declarations(
            declarations(functions=[candidate]), config
        )


def test_symbol_inventory_reports_missing_symbols(config, tmp_path):
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(
            functions=[
                function("library_one", "int"),
                function("library_two", "int"),
            ]
        ),
        config,
    )
    inventory = tmp_path / "symbols.txt"
    inventory.write_text("000 T library_one\n", encoding="utf-8")
    with pytest.raises(CudaOxideBindingError, match="library_two"):
        verify_symbol_inventory(plan, str(inventory))


def test_symbol_inventory_requires_exact_selected_surface(config, tmp_path):
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(functions=[function("library_one", "int")]), config
    )
    inventory = tmp_path / "symbols.txt"
    inventory.write_text("library_one\nunselected_helper\n", encoding="utf-8")
    with pytest.raises(CudaOxideBindingError, match="ungenerated"):
        verify_symbol_inventory(plan, str(inventory))

    inventory.write_text("library_one\n", encoding="utf-8")
    assert verify_symbol_inventory(plan, str(inventory))["status"] == "verified"


def test_symbol_inventory_rejects_malformed_entries(config, tmp_path):
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(functions=[function("library_one", "int")]), config
    )
    inventory = tmp_path / "symbols.txt"
    inventory.write_text("library_one\nnot-a-c-symbol\n", encoding="utf-8")
    with pytest.raises(CudaOxideBindingError, match="line 2"):
        verify_symbol_inventory(plan, str(inventory))


def test_constants_cannot_collide_after_rust_name_mapping(config):
    enum = SimpleNamespace(
        name="",
        underlying_type=FakeType("int"),
        enumerators=["self"],
        enumerator_values=[0],
    )
    constant = SimpleNamespace(
        name="self_",
        qual_name="self_",
        type_=FakeType("const int"),
        value_serialized="1",
    )
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(enums=[enum]), config
    )
    with pytest.raises(CudaOxideBindingError, match="conflicts with parsed"):
        render_cuda_oxide_bindings(plan, constant_decls=[constant])


def test_identity_record_typedef_is_emitted_once(config):
    record = SimpleNamespace(
        name="record_t",
        sizeof_=4,
        alignof_=4,
        fields=[SimpleNamespace(name="value", type_=FakeType("int"))],
    )
    typedef = SimpleNamespace(
        name="record_t",
        underlying_name="this spelling must not be parsed",
        underlying_type=FakeType("struct record_t"),
    )
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(
            functions=[
                function("library_record", "void", (("record", "record_t *"),))
            ],
            structs=[record],
            typedefs=[typedef],
        ),
        config,
    )
    assert [item.name for item in plan.structs] == ["record_t"]
    assert plan.type_aliases == []
    rendered, _ = render_cuda_oxide_bindings(plan)
    assert rendered.count("pub type record_t =") == 1


def test_public_alias_cannot_shadow_another_native_symbol(config):
    with pytest.raises(
        CudaOxideBindingError, match="conflicts with native symbol"
    ):
        CudaOxideBindingPlan.from_declarations(
            declarations(
                functions=[
                    function("library_foo", "int"),
                    function("library_library_foo", "int"),
                ]
            ),
            config,
        )


def test_rust_keyword_function_names_use_raw_identifiers(config):
    plan = CudaOxideBindingPlan.from_declarations(
        declarations(
            functions=[
                function("match", "int"),
                function("union", "int"),
                function("library_type", "int"),
            ]
        ),
        config,
    )
    rendered, _ = render_cuda_oxide_bindings(plan)

    assert "pub fn r#match() -> i32;" in rendered
    assert "pub fn r#union() -> i32;" in rendered
    assert "pub use self::library_type as r#type;" in rendered

    with pytest.raises(CudaOxideBindingError, match="exact CUDA-Oxide"):
        CudaOxideBindingPlan.from_declarations(
            declarations(functions=[function("self", "int")]), config
        )


def test_cuda_arch_macro_is_derived_and_mismatch_is_rejected(config):
    assert config.parser_defines == ["__CUDA_ARCH__=900"]
    raw = dict(config.raw_config)
    raw["Predefined Macros"] = ["__CUDA_ARCH__=800"]
    with pytest.raises(ValueError, match="does not match"):
        CudaOxideConfig(raw)

    raw = copy.deepcopy(config.raw_config)
    raw["GPU Arch"] = ["sm_90a"]
    assert CudaOxideConfig(raw).parser_defines == ["__CUDA_ARCH__=900"]


def test_unknown_cuda_oxide_configuration_is_rejected(config):
    raw = copy.deepcopy(config.raw_config)
    raw["CUDA Oxide"]["CUDA Header Mode"] = True
    with pytest.raises(ValueError, match="CUDA Header Mode"):
        CudaOxideConfig(raw)


def test_round_one_ignores_numba_argument_intents(config):
    raw = copy.deepcopy(config.raw_config)
    raw["Function Argument Intents"] = {"library_copy": {"output": "out"}}
    assert CudaOxideConfig(raw).output_name == config.output_name


@pytest.mark.parametrize(
    ("entry_point", "format_option"),
    [
        ("dispatcher", None),
        ("dispatcher", "--run-format"),
        ("dedicated", None),
        ("dedicated", "-fmt"),
    ],
)
@pytest.mark.parametrize("backend", ["cuda-oxide", ["cuda-oxide"]])
@pytest.mark.parametrize("bypass_override", [None, False, True])
def test_shared_yaml_generates_rust_with_independent_output(
    config,
    tmp_path,
    monkeypatch,
    entry_point,
    format_option,
    backend,
    bypass_override,
):
    from numbast.tools import cuda_oxide_binding_generator as generator

    raw = copy.deepcopy(config.raw_config)
    raw["Backend"] = backend
    raw["Output Name"] = "python_bindings.py"
    raw["Function Argument Intents"] = {"library_copy": {"output": "out"}}
    raw["CUDA Oxide"]["Bypass Parse Errors"] = True
    config_path = tmp_path / "shared.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    parsed = declarations(functions=[function("library_copy", "int")])

    rustfmt = tmp_path / "rustfmt"
    rustfmt.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        'assert sys.argv[1:] == ["--edition", "2024", "--emit", "stdout"]\n'
        'sys.stdout.write(sys.stdin.read() + "// formatted by rustfmt\\n")\n',
        encoding="utf-8",
    )
    rustfmt.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))

    def generate(config, output_dir, config_path, *, run_format):
        return generate_cuda_oxide_bindings(
            config,
            output_dir,
            config_path=config_path,
            declarations=parsed,
            run_format=run_format,
        )

    monkeypatch.setattr(generator, "generate_cuda_oxide_bindings", generate)
    if entry_point == "dispatcher":
        command = static_binding_generator
    elif entry_point == "dedicated":
        command = generator.cuda_oxide_binding_generator

    argv = ["--cfg-path", str(config_path), "--output-dir", str(tmp_path)]
    if format_option is not None:
        argv.extend([format_option, "false"])
    if bypass_override is not None:
        argv.extend(["-noraise", str(bypass_override).lower()])
    result = CliRunner().invoke(command, argv)

    assert result.exit_code == 0, result.output
    rust_path = tmp_path / "bindings.rs"
    rust = rust_path.read_text()
    assert "pub fn library_copy() -> i32;" in rust
    assert ("// formatted by rustfmt" in rust) is (format_option is None)
    manifest = json.loads((tmp_path / "bindings.manifest.json").read_text())
    command = manifest["generator"]["generation_command"]
    if format_option is not None:
        assert command[-2:] == ["--run-format", "false"]
    assert manifest["artifacts"]["rust_module"] == str(rust_path)
    assert manifest["symbols"][0]["native_name"] == "library_copy"
    assert manifest["source"]["parser"]["bypass_parse_errors"] is (
        True if bypass_override is None else bypass_override
    )
    assert not (tmp_path / "python_bindings.py").exists()


def test_missing_rustfmt_warns_and_writes_bindings(
    config, tmp_path, monkeypatch
):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.warns(UserWarning, match="rustfmt is not on PATH"):
        rust_path, _ = generate_cuda_oxide_bindings(
            config, tmp_path, declarations=declarations(), run_format=True
        )
    assert Path(rust_path).is_file()


def test_failed_rustfmt_leaves_existing_outputs_intact(
    config, tmp_path, monkeypatch
):
    rustfmt = tmp_path / "rustfmt"
    rustfmt.write_text("#!/bin/sh\necho 'invalid Rust' >&2\nexit 1\n")
    rustfmt.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    rust_path = tmp_path / config.output_name
    manifest_path = tmp_path / config.manifest_name
    rust_path.write_text("previous Rust")
    manifest_path.write_text("previous manifest")

    with pytest.raises(
        CudaOxideBindingError, match="rustfmt failed: invalid Rust"
    ):
        generate_cuda_oxide_bindings(
            config, tmp_path, declarations=declarations(), run_format=True
        )

    assert rust_path.read_text() == "previous Rust"
    assert manifest_path.read_text() == "previous manifest"


def test_failed_atomic_write_removes_temporary_file(tmp_path):
    rust_path = tmp_path / "bindings.rs"
    rust_path.write_text("previous Rust", encoding="utf-8")

    with pytest.raises(UnicodeEncodeError):
        _write_text_atomic(rust_path, "\ud800")

    assert rust_path.read_text(encoding="utf-8") == "previous Rust"
    assert list(tmp_path.iterdir()) == [rust_path]


@pytest.mark.parametrize(
    "backend",
    ["numba-cuda", ["numba-cuda"], "unknown", ["cuda-oxide", "numba-cuda"]],
)
def test_dedicated_command_rejects_incompatible_backend_before_generation(
    config, tmp_path, monkeypatch, backend
):
    from numbast.tools import cuda_oxide_binding_generator as generator

    raw = copy.deepcopy(config.raw_config)
    raw["Backend"] = backend
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    def unexpected_generation(*args, **kwargs):
        pytest.fail("Invalid backend reached generation")

    monkeypatch.setattr(
        generator, "generate_cuda_oxide_bindings", unexpected_generation
    )
    result = CliRunner().invoke(
        generator.cuda_oxide_binding_generator,
        ["--cfg-path", str(config_path), "--output-dir", str(tmp_path)],
    )

    assert result.exit_code == 1
    assert "Error:" in result.output
    assert not (tmp_path / "bindings.rs").exists()


@pytest.mark.parametrize(
    ("name", "c_type", "value", "expected"),
    [
        ("COUNT", "const int", "42", "pub const COUNT: i32 = 42;"),
        ("ENABLED", "const bool", "1", "pub const ENABLED: bool = true;"),
        ("SCALE", "const float", "2", "pub const SCALE: f32 = 2.0;"),
        ("RATIO", "const double", "1.25", "pub const RATIO: f64 = 1.25;"),
        (
            "LIMIT",
            "const double",
            "+Inf",
            "pub const LIMIT: f64 = f64::INFINITY;",
        ),
    ],
)
def test_parsed_globals_are_emitted_without_constant_configuration(
    config, tmp_path, name, c_type, value, expected
):
    declaration = SimpleNamespace(
        name=name,
        qual_name=name,
        type_=FakeType(c_type),
        value_serialized=value,
    )
    rust_path, manifest_path = generate_cuda_oxide_bindings(
        config,
        tmp_path,
        declarations=declarations(global_constants=[declaration]),
    )
    assert expected in Path(rust_path).read_text()
    constants = json.loads(Path(manifest_path).read_text())["constants"]
    assert constants[0]["name"] == name
    assert constants[0]["source"] == "declaration"


def test_rust_output_and_manifest_names_must_differ(config):
    raw = copy.deepcopy(config.raw_config)
    raw["CUDA Oxide"]["Manifest Name"] = raw["CUDA Oxide"]["Output Name"]
    with pytest.raises(ValueError, match="must differ"):
        CudaOxideConfig(raw)


def test_real_ast_canopy_c_device_parse(tmp_path):
    header = Path(__file__).with_name("data") / "c_device_round1.h"
    parsed_config = CudaOxideConfig(
        {
            "Entry Point": str(header),
            "File List": [str(header)],
            "GPU Arch": ["sm_80"],
            "Backend": "cuda-oxide",
            "CUDA Oxide": {
                "Output Name": "bindings.rs",
                "LTOIR Inputs": ["device_api.ltoir"],
                "Bypass Parse Errors": True,
            },
        }
    )
    rust_path, manifest_path = generate_cuda_oxide_bindings(
        parsed_config, tmp_path
    )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert [symbol["native_name"] for symbol in manifest["symbols"]] == [
        "round1_accumulate",
        "round1_add",
        "round1_apply",
    ]
    assert 'unsafe extern "C"' in Path(rust_path).read_text(encoding="utf-8")


def test_real_ast_canopy_globals_are_emitted_automatically(tmp_path):
    from ast_canopy.api import Declarations

    if "global_constants" not in Declarations.__dataclass_fields__:
        pytest.skip("requires AST Canopy global constant collection")
    header = tmp_path / "constants.h"
    header.write_text(
        "constexpr int BASE = 6;\n"
        "const int COUNT = BASE * 7;\n"
        "static const unsigned long long LIMIT = 18446744073709551615ULL;\n"
        "constexpr bool ENABLED = true;\n"
        "constexpr double RATIO = 1.2345678901234567;\n"
        "enum Status { ready = 2 };\n"
        "const Status DEFAULT_STATUS = ready;\n"
    )
    config = CudaOxideConfig(
        {
            "Entry Point": str(header),
            "File List": [str(header)],
            "GPU Arch": ["sm_80"],
            "CUDA Oxide": {"LTOIR Inputs": ["api.ltoir"]},
        }
    )
    rust_path, manifest_path = generate_cuda_oxide_bindings(config, tmp_path)
    rendered = Path(rust_path).read_text()
    assert "pub const COUNT: i32 = 42;" in rendered
    assert "pub const LIMIT: u64 = 18446744073709551615;" in rendered
    assert "pub const ENABLED: bool = true;" in rendered
    assert "pub const RATIO: f64 = 1.2345678901234567;" in rendered
    assert "pub const DEFAULT_STATUS: Status = 2;" in rendered
    constants = json.loads(Path(manifest_path).read_text())["constants"]
    assert (
        next(item for item in constants if item["name"] == "COUNT")["source"]
        == "declaration"
    )


def test_lightweight_generator_import_does_not_import_numba():
    source_root = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(source_root)
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import numbast.tools.cuda_oxide_binding_generator; "
                "assert 'numba' not in sys.modules"
            ),
        ],
        check=True,
        env=environment,
    )
