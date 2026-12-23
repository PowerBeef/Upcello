"""Exercise orchestration with inert fixtures and no model execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark
import device_report
import fetch_models
import fixtures
import upcello_quality_eval as quality


def test_download_corrupt_partial_is_never_published(monkeypatch, tmp_path):
    spec = dict(filename="model", bytes=3, sha256="0" * 64, downloadURL="https://example.invalid/model")
    monkeypatch.setitem(fixtures.MODELS, "studio", spec)
    (tmp_path / "model.upcello.partial").write_bytes(b"abc")
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=AssertionError("network access")))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_models.fetch("studio", tmp_path)
    assert not (tmp_path / "model").exists()


def test_no_stale_photo_when_cli_does_not_write(monkeypatch, tmp_path):
    image = tmp_path / "photo.png"
    old = tmp_path / "upcello_studio.png"
    for path in (image, old):
        Image.new("RGB", (32, 32)).save(path)
    monkeypatch.setattr(quality, "verify_models", lambda *_: None)
    response = dict(ok=True, command="upscale", result=dict(heapMiB=768, tierID=2, totalGpuMilliseconds=1))
    monkeypatch.setattr(subprocess, "run", Mock(return_value=subprocess.CompletedProcess([], 0, json.dumps(response))))
    monkeypatch.setattr(sys, "argv", ["quality", "audit-tiers", "--cli", "unused", "--tiers", "studio",
                                      "--out-dir", str(tmp_path), "--input-image", str(image), "--scale", "1"])
    with pytest.raises(SystemExit) as exc:
        quality.main()
    assert exc.value.code == 2
    assert old.is_file() and not (tmp_path / "quality_report.json").exists()


def test_shader_only_builds_use_bundled_library_before_sibling(tmp_path):
    control, candidate = (tmp_path / label / "upcello" for label in ("control", "candidate"))
    for cli in (control, candidate):
        cli.parent.mkdir()
        cli.write_bytes(b"same executable")
    with pytest.raises(ValueError, match="Metal libraries"):
        fixtures.require_distinct_builds(candidate, control)
    for cli in (control, candidate):
        (cli.parent / "default.metallib").write_bytes(b"old")
    with pytest.raises(ValueError, match="Metal libraries"):
        fixtures.require_distinct_builds(candidate, control)
    lib = candidate.parent / "UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"new")
    link = tmp_path / "link"
    link.symlink_to(candidate)
    fixtures.require_distinct_builds(link, control)
    assert fixtures.metallib_sha256(link) == fixtures.sha256(lib)
    lib.write_bytes(b"old")
    (candidate.parent / "default.metallib").write_bytes(b"unused")
    with pytest.raises(ValueError, match="Metal libraries"):
        fixtures.require_distinct_builds(link, control)


def test_benchmark_matrix_order_and_receipts(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "verify_models", lambda *_: None)
    monkeypatch.setattr(subprocess, "check_output", Mock(return_value="test"))
    calls = []

    def record(cmd, **kwargs):
        calls.append(cmd)
        strip = "--strip-512" in cmd
        data = dict(heapMiB=512 if strip else 768, strip512Mode=strip, tierID=3 if "reference" in Path(cmd[2]).name else 2,
                    runs=2, warmupRuns=1, perRunTotalMs=[1, 1], tilesPerRun=1, meanTotalMs=1, cvPercent=0)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(dict(command="bench", ok=True, result=data)))

    monkeypatch.setattr(subprocess, "run", record)
    options = argparse.Namespace(reference_cli=Path(benchmark.__file__), cases=list(benchmark.CASES), models_dir=tmp_path, cli=Path(__file__),
                                 runs=2, warmup=1, compare=None, max_regression_pct=None, profile=False)
    benchmark.capture(options, tmp_path)
    assert benchmark.DEFAULT_CASES == ("studio", "studio-strip")
    assert [c[0] for c in calls] == [str(options.cli)] * 2 + [str(options.reference_cli)] * 2
    assert ["--strip-512" in cmd for cmd in calls] == [False, True, False, True]
    assert [Path(cmd[2]).name for cmd in calls] == [
        fixtures.MODELS[t]["filename"] for t in ("studio", "studio", "reference", "reference")]
    assert all((tmp_path / f"{case}.json").is_file() for case in options.cases)
    options.compare = tmp_path
    manifest = tmp_path / "manifest.json"
    previous = json.loads(manifest.read_text())
    assert previous["complete"]
    previous["complete"] = False
    manifest.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match="Incomplete"):
        benchmark.capture(options, tmp_path)
    previous["complete"] = True
    previous["cases"]["studio"] = "different"
    manifest.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match="digest"):
        benchmark.capture(options, tmp_path)
    assert len(calls) == 4


def test_device_report_rejects_synthetic_oracle(tmp_path):
    outputs = tmp_path / "device-outputs"
    outputs.mkdir()
    (outputs / "ios_oracle_benchmark_telemetry.json").write_text('{"usedGoldenOracleInput":false}')
    (outputs / "ios_multitile_checkpoint_report.json").write_text("{}")
    with pytest.raises(ValueError, match="oracle"):
        device_report.report(tmp_path, skip_soak=True)


def test_attention_fixtures_cover_scales_and_timestep_extremes():
    import attention_qc as qc

    cases = set()
    for name, scale, creativity, tensor in qc.scenes():
        cases.add((name, scale, creativity))
        _, index = qc.timestep_for(scale, creativity)
        assert 0 <= index < 26
        if name == "arch":
            assert tensor is None
        else:
            assert tensor.shape == (1, 3, 1024, 1024)
            assert tensor.isfinite().all()
    assert len(cases) == 8
    assert {s for _, s, _ in cases} == {1, 2, 4}
    assert {0, 8} <= {c for _, _, c in cases}


def test_attention_rejects_wrong_heap_and_missing_output(monkeypatch, tmp_path):
    import attention_qc as qc

    payload = dict(ok=True, command="bench-tile", result=dict(heapMiB=768, tierID=2, totalMs=1))
    calls = []

    def intercept(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload))

    monkeypatch.setattr(subprocess, "run", intercept)
    args = (tmp_path / "cli", tmp_path, "studio", 512, tmp_path / "in.f32", tmp_path / "out.f32", 0.244, 19)
    with pytest.raises(ValueError, match="Invalid CLI result"):
        qc.render(*args)
    assert "--strip-512" in calls[0]
    payload["result"]["heapMiB"] = 512
    with pytest.raises(FileNotFoundError):
        qc.render(*args)


def test_attention_summary_separates_oracle_from_cross_heap(monkeypatch, tmp_path):
    import attention_qc as qc

    monkeypatch.setattr(qc, "load_rgb_f32", lambda _: (None, {}))
    monkeypatch.setattr(qc, "make_diff_heatmap", lambda *_: None)
    sheets = []
    monkeypatch.setattr(qc, "build_contact_sheet", lambda _, path, *_args: sheets.append(path.name))
    metrics = dict(psnr_rgb_db=42, ms_ssim=0.999, delta_e2000_mean=0.4)
    scene = {name: dict(vs_reference=metrics, vs_oracle=dict(metrics, psnr_rgb_db=45))
             for name in ("control_768", "control_512", "candidate_768", "candidate_512", "reference")}
    report = {"scenes": {"arch_x4_c4": scene}}
    qc.write_summary(tmp_path, report)
    summary = (tmp_path / "summary.md").read_text()
    assert sheets == ["768.png", "512.png"]
    assert "42.000 → 42.000" in summary and "reference | 45.000" in summary
    assert "Reference across heaps" not in summary
    scene["reference_strip"] = dict(vs_reference=metrics, exact=False)
    qc.write_summary(tmp_path, report)
    assert "arch_x4_c4 | No | 42.000" in (tmp_path / "summary.md").read_text()


@pytest.mark.parametrize("changed", [None, "studio_768", "studio_512", "reference_768", "reference_512"])
def test_attention_exact_gate_records_each_heap(monkeypatch, tmp_path, changed):
    import attention_qc as qc

    args = argparse.Namespace(cli=tmp_path / "new", control_cli=tmp_path / "old",
                              npz=tmp_path / "fixture", models_dir=tmp_path, out_dir=tmp_path / "qc",
                              reference_cli=tmp_path / "new-qc", reference_control_cli=tmp_path / "old-qc",
                              require_exact=True, reference_strip=False)
    for path in (args.cli, args.control_cli, args.reference_cli, args.reference_control_cli, args.npz):
        path.write_bytes(path.name.encode())
    def prepare(_, dest):
        dest.mkdir()
        (dest / "golden_bicubic.f32").write_bytes(b"input")

    monkeypatch.setattr(qc, "prepare_oracle", prepare)
    monkeypatch.setattr(qc, "verify_models", lambda *_: None)
    monkeypatch.setattr(qc, "scenes", lambda: [("arch", 4, 4, None)])
    monkeypatch.setattr(qc, "load_rgb_f32", lambda _: (None, {}))
    monkeypatch.setattr(qc, "evaluate_pair", lambda *_: None)
    monkeypatch.setattr(qc, "asdict", lambda _: {"psnr_rgb_db": 42})
    monkeypatch.setattr(qc, "write_summary", lambda *_: None)

    def render(cli, _, tier, heap, source, dest, *params):
        data = tier if tier == "reference" else f"studio_{heap}"
        pair = (args.reference_cli, args.reference_control_cli) if tier == "reference" else (args.cli, args.control_cli)
        assert cli in pair
        if cli == pair[0] and changed == f"{tier}_{heap}":
            data += "-changed"
        dest.write_bytes(data.encode())

    monkeypatch.setattr(qc, "render", render)
    if changed:
        with pytest.raises(SystemExit, match=changed):
            qc.run(args)
    else:
        qc.run(args)
    report = json.loads((args.out_dir / "results.json").read_text())
    assert report["complete"] and report["passed"] == (changed is None)
    checks = report["scenes"]["arch_x4_c4"]["exact_checks"]
    assert len(checks) == 4
    assert [k for k, ok in checks.items() if not ok] == ([changed] if changed else [])


def test_reference_cases_cover_all_public_pairs_and_baked_rows(tmp_path):
    import reference_qc as qc

    rows = list(qc.cases(tmp_path, True))
    assert len(rows) == len({key for key, *_ in rows}) == 30
    assert {index for _, _, _, index in rows} == set(range(26))
    for scale in (1, 2, 4):
        for creativity in range(9):
            assert any(key.endswith(f"_x{scale}_c{creativity}") and (t, i) == qc.timestep_for(scale, creativity)
                       for key, _, t, i in rows)


@pytest.mark.parametrize("mismatch", ["strip", "control", None])
def test_reference_requires_bit_equality_and_preserves_failure_receipts(tmp_path, monkeypatch, mismatch):
    import numpy as np
    import reference_qc as qc

    def stub_render(cli, _models, tier, heap, _source, dest, _t, _index):
        assert tier == "reference" and heap == (512 if dest.stem == "strip" else 768)
        assert (cli.name == "old") == (dest.stem == "control")
        image = np.zeros((1, 1, 3), dtype="<f4")
        if dest.stem == mismatch:
            image[0, 0, 1] = -0.0
        image.tofile(dest)
        return image

    monkeypatch.setattr(qc, "render", stub_render)
    monkeypatch.setattr(qc, "verify_models", lambda *_: None)
    monkeypatch.setattr(qc, "prepare_oracle", lambda *_: None)
    monkeypatch.setattr(qc, "cases", lambda *_: [("test", Path(__file__), 0.244, 19)])
    monkeypatch.setattr(qc, "evaluate_pair", lambda *_: None)
    monkeypatch.setattr(qc, "asdict", lambda _: {})
    old = tmp_path / "old"
    old.write_text("previous CLI")
    args = argparse.Namespace(out_dir=tmp_path / "out", models_dir=tmp_path, cli=Path(__file__),
                              control_cli=old, npz=Path(__file__), all_timesteps=False)
    if mismatch:
        with pytest.raises(SystemExit, match="bit mismatches"):
            qc.run(args)
    else:
        qc.run(args)
    data = json.loads((args.out_dir / "results.json").read_text())
    assert data["complete"] and data["passed"] == (mismatch is None)
    for name, cmp in data["scenes"]["test"]["comparisons"].items():
        assert cmp["different"] == int(name == mismatch)
        assert cmp["max_abs"] == 0.0
    with pytest.raises(FileExistsError):
        qc.run(args)


def test_production_check_rejects_offline_binary_and_shadowed_library(tmp_path):
    """Use inert files to test both library search locations without launching the CLI."""
    product = tmp_path / "upcello"
    library = tmp_path / "default.metallib"
    bundled = tmp_path / "UpcelloRuntime_UpcelloKernels.bundle/Contents/Resources/UpcelloKernels.metallib"
    bundled.parent.mkdir(parents=True)
    command = ["bash", str(fixtures.ROOT / "scripts/check_studio_build.sh"), str(product), str(library)]

    def passes():
        return subprocess.run(command, capture_output=True).returncode == 0

    studio = b"\0dit_matmul_w8a8_qkv_fused\0"
    offline = studio + b"dit_matmul_bf16_qkv_fused\0"
    product.write_bytes(b"kandinsky-sr2-studio")
    library.write_bytes(studio)
    assert passes()
    bundled.write_bytes(offline)
    assert not passes()
    bundled.write_bytes(studio)
    assert passes()
    library.write_bytes(offline)
    assert not passes()
    library.write_bytes(studio)
    product.write_bytes(b"kandinsky-sr2-reference")
    assert not passes()

    # A pre-optimization VAE library still has all of the projection symbols.
    original = studio + b"vae_mid_flash_attention_d512_i8qk_8sg\0"
    updated = original + b"vae_mid_flash_attention_d512_i8qk_local_8sg\0"
    product.write_bytes(updated)
    library.write_bytes(updated)
    bundled.write_bytes(original)
    assert not passes()
    bundled.write_bytes(updated)
    assert passes()
    library.write_bytes(original)
    assert not passes()
