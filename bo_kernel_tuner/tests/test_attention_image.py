"""CPU checks for the FA1 image gate. No CUDA driver or compiler required."""

import xml.etree.ElementTree as ET

import pytest

from bo_kernel_tuner.configs.search_spaces import attention_prune_reason, grid_configs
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
    plan = dict(fa.plan(), gpu_tests=30, versions=attention.VERSIONS)
    rows = []
    for length, dim in fa.SHAPES:
        for params in grid_configs(plan["search_space"]):
            reason = attention_prune_reason(params, dim)
            row = dict(
                arch=89,
                triton="3.5.0",
                pointer_alignment=16,
                shared_limit=image.SHARED_LIMIT,
                seq_len=length,
                head_dim=dim,
                params=params,
                state=reason or "compiled",
            )
            if not reason:
                row.update(
                    shared_bytes=image.SHARED_LIMIT,
                    over_shared_limit=False,
                    cubin_sha256="1" * 64,
                    text_sha256="2" * 64,
                )
            rows.append(row)
    return plan, rows


def test_fixed_control_must_fit_but_other_overages_stay_visible(inventory):
    plan, rows = inventory
    rows[0].update(shared_bytes=image.SHARED_LIMIT + 1, over_shared_limit=True)
    summary = image.check_inventory(plan, rows)
    assert [case["compiled"] for case in summary.values()] == [30, 36, 30, 36]
    assert summary["s2048_d64"]["over_limit"] == 1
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
        {"cubin_sha256": ""},
        {"text_sha256": "missing"},
        {"shared_bytes": -1},
        {"over_shared_limit": True},
        {"seq_len": 512},
    ],
)
def test_malformed_compilation_evidence(inventory, change):
    plan, rows = inventory
    rows[0].update(change)
    with pytest.raises(ValueError):
        image.check_inventory(plan, rows)


def test_no_missing_duplicate_or_extra_rows(inventory):
    plan, rows = inventory
    for bad in (rows[:-1], rows + [rows[0]], [rows[1], *rows[1:]]):
        with pytest.raises(ValueError):
            image.check_inventory(plan, bad)
    plan["triplets"] -= 1
    with pytest.raises(ValueError, match="dry run"):
        image.check_inventory(plan, rows)
