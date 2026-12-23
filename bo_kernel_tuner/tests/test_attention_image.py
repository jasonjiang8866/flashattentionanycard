"""CPU checks for the FA1 image gate. No CUDA driver or compiler required."""

import json
import xml.etree.ElementTree as ET

import pytest

from bo_kernel_tuner.tuner import attention as fa
from runpod import attention
from runpod import attention_image as image


def test_revision_and_packages(monkeypatch, tmp_path):
    revision = "a" * 40
    (tmp_path / "SOURCE_REVISION").write_text(revision + "\n")
    monkeypatch.setattr(image.launch, "ROOT", tmp_path)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    installed = dict(attention.VERSIONS)
    monkeypatch.setattr(image, "version", installed.__getitem__)
    assert image.check_image(revision) == attention.VERSIONS
    with pytest.raises(ValueError, match="revision"):
        image.check_image("f" * 40)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    with pytest.raises(ValueError, match="interpreter"):
        image.check_image(revision)
    installed["torch"] = "2.9.0+cpu"
    with pytest.raises(ValueError, match="package"):
        image.check_image(revision)


def test_interpreter_cannot_substitute_for_cuda(tmp_path):
    path = tmp_path / "tests.xml"
    suite = ET.Element("testsuite")
    for name in attention._case_names("interpreter"):
        ET.SubElement(
            suite, "testcase", name=name, classname="bo_kernel_tuner.tests.test_flash_attn_fwd"
        )
    tree = ET.ElementTree(suite)
    tree.write(path)
    assert len(attention.validate_tests(path, interpreter=True)) == 29
    with pytest.raises(ValueError, match="30 attention CUDA"):
        attention.validate_tests(path)
    ET.SubElement(suite[0], "skipped")
    tree.write(path)
    with pytest.raises(RuntimeError, match="skips"):
        attention.validate_tests(path, interpreter=True)


@pytest.fixture
def inventory():
    # Independent sm89 compilation, separate from the CI record used by the gate.
    plan = dict(fa.plan(), gpu_tests=30, versions=attention.VERSIONS)
    path = image.REFERENCE.with_name("local-sm89.jsonl")
    return plan, [image.decode_record(line) for line in path.read_bytes().splitlines()]


def test_duplicate_json_keys_cannot_hide_conflicting_fields():
    with pytest.raises(ValueError, match="Duplicate"):
        image.decode_record('{"params":{"BLOCK_N":128,"BLOCK_N":32}}')


def test_reference_exclusions_are_also_checked(inventory, tmp_path, monkeypatch):
    plan, rows = inventory
    reviewed = attention.read(image.REFERENCE)
    excluded = next(r for r in reviewed["inventory"] if r["state"] != "compiled")
    excluded["cubin_sha256"] = "a" * 64
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(reviewed))
    monkeypatch.setattr(image, "REFERENCE", path)
    with pytest.raises(ValueError, match="fields"):
        image.check_inventory(plan, rows)


def test_fixed_control_must_fit_but_other_overages_stay_visible(inventory):
    plan, rows = inventory
    summary = image.check_inventory(plan, rows)
    assert [case["compiled"] for case in summary.values()] == [30, 36, 30, 36]
    assert [case["over_limit"] for case in summary.values()] == [0, 8, 0, 8]
    fixed = next(row for row in rows if row["params"] == fa.FIXED)
    fixed.update(shared_bytes=image.SHARED_LIMIT + 1, over_shared_limit=True)
    with pytest.raises(ValueError, match="fixed control"):
        image.check_inventory(plan, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"state": "compile_failed"},
        {"state": "prune_bn_gt_d"},
        {"arch": 80},
        {"pointer_alignment": 1},
        {"pointer_alignment": 16.0},
        {"cubin_sha256": ""},
        {"cubin_sha256": None},
        {"text_sha256": "missing"},
        {"text_sha256": 123},
        {"shared_bytes": -1},
        {"over_shared_limit": True},
        {"seq_len": 512},
        {"unexpected": True},
    ],
)
def test_malformed_compilation_evidence(inventory, change):
    plan, rows = inventory
    rows[0].update(change)
    with pytest.raises(ValueError):
        image.check_inventory(plan, rows)


@pytest.mark.parametrize("reason", ["prune_bn_gt_d", "prune_bn_gt_bm"])
@pytest.mark.parametrize(
    "extra",
    [
        {"cubin_sha256": "0" * 64},
        {"text_sha256": "1" * 64},
        {"shared_bytes": 0},
        {"over_shared_limit": False},
        {"unexpected": None},
    ],
)
def test_excluded_rows_have_only_grid_fields(inventory, reason, extra):
    plan, rows = inventory
    next(row for row in rows if row["state"] == reason).update(extra)
    with pytest.raises(ValueError, match="fields"):
        image.check_inventory(plan, rows)


@pytest.mark.parametrize(
    "key", ["params", "cubin_sha256", "text_sha256", "shared_bytes", "over_shared_limit"]
)
def test_compiled_rows_require_all_fields(inventory, key):
    plan, rows = inventory
    del rows[0][key]
    with pytest.raises(ValueError, match="fields"):
        image.check_inventory(plan, rows)


def test_tile_dimensions_must_be_integers(inventory):
    plan, rows = inventory
    rows[0]["params"]["BLOCK_M"] = float(rows[0]["params"]["BLOCK_M"])
    with pytest.raises(ValueError, match="inventory row"):
        image.check_inventory(plan, rows)


def test_compare_instructions_and_resources_without_matching_debug_metadata(inventory):
    plan, rows = inventory
    row = rows[0]
    row["cubin_sha256"] = "a" * 64
    original = row.copy()
    image.check_inventory(plan, rows)
    assert row == original
    for change in ({"text_sha256": "b" * 64}, {"shared_bytes": original["shared_bytes"] + 1}):
        rows[0] = dict(original, **change)
        with pytest.raises(ValueError, match="instructions or resources"):
            image.check_inventory(plan, rows)


def test_no_missing_duplicate_or_extra_rows(inventory):
    plan, rows = inventory
    for bad in (rows[:-1], rows + [rows[0]], [rows[1], *rows[1:]]):
        with pytest.raises(ValueError):
            image.check_inventory(plan, bad)
    plan["triplets"] -= 1
    with pytest.raises(ValueError, match="dry run"):
        image.check_inventory(plan, rows)
