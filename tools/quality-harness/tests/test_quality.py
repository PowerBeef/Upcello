"""Offline regression checks. No network, device, Metal commands or model runs."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixtures
import upcello_quality_eval as quality


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["quality", *map(str, args)])
    return quality.main()


def test_npz_to_raw_matches_packer_layout(tmp_path):
    array = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
    array[0, 1, 4, 6] = 0.625
    source = tmp_path / "fixture.npz"
    np.savez_compressed(source, bicubic=array, tile_rgb=array, baked_index=19, timestep=0.244)
    fixtures.prepare_oracle(source, tmp_path)
    path = tmp_path / "golden_tile_rgb.f32"
    assert json.loads((tmp_path / "oracle.json").read_text())[path.name] == fixtures.sha256(path)
    raw = quality.load_rgb_f32(path)[0]
    np.testing.assert_array_equal(raw, quality.load_rgb_f32(source)[0])
    assert raw[4, 6, 1] == 0.625
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="float32"):
        quality.load_rgb_f32(path)


@pytest.mark.parametrize("index,time", [(18, 0.244), (19, 0.3), (19, np.nan)])
def test_wrong_conditioning_fails(tmp_path, index, time):
    path = tmp_path / "wrong.npz"
    np.savez(path, bicubic=[], tile_rgb=[], baked_index=index, timestep=time)
    with pytest.raises(ValueError, match="timestep"):
        fixtures.prepare_oracle(path, tmp_path)


@pytest.mark.parametrize("data", [np.zeros((24, 24)), np.full((12, 12, 3), np.inf),
                                   np.full((3, 16, 16), np.nan), np.ones((2, 3, 12, 12))])
def test_invalid_tensor_fails(tmp_path, data):
    path = tmp_path / "invalid.npz"
    np.savez(path, tile_rgb=data)
    with pytest.raises(ValueError, match="Invalid"):
        quality.load_rgb_f32(path)


def test_identity_and_known_error():
    black = np.zeros((66, 65, 3), np.float32)
    white = np.ones_like(black)
    same = quality.evaluate_pair(white, white)
    assert same.ms_ssim == same.ssim == 1
    assert same.mae == same.max_abs_err == same.delta_e2000_mean == 0
    opposite = quality.evaluate_pair(black, white)
    assert opposite.psnr_rgb_db == 0
    assert opposite.delta_e2000_mean == pytest.approx(100, abs=0.001)
    assert 0 <= opposite.ms_ssim < 1
    with pytest.raises(ValueError, match="Shape mismatch"):
        quality.evaluate_pair(black, white[:-1])


def test_shifted_tile_and_flat_region_seam():
    assert quality.seam_coordinates(1024, 1024, 768) == []
    assert quality.seam_coordinates(1536, 1024, 768) == [512, 768, 1024]
    assert len(quality.seam_coordinates(4096, 1024, 768)) == 12
    flat = np.zeros((8, 1536, 3), np.float32)
    assert quality.compute_seam_continuity(flat[:, :1024])["mean_seam_ratio"] is None
    flat[:, 512:] = 1
    seams = quality.compute_seam_continuity(flat)
    assert seams["seam_boundaries_checked"] == 3
    assert seams["max_seam_ratio"] > 1000


def test_cli_thresholds_machine_report_and_sheet(tmp_path, monkeypatch):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (64, 48), "black").save(a)
    Image.new("RGB", (64, 48), "white").save(b)
    report = tmp_path / "compare.json"
    sheet = tmp_path / "compare.png"
    options = ("compare", "--candidate", a, "--out-json", report, "--exact", "--min-psnr", 40,
               "--min-ms-ssim", 0.99, "--max-delta-e", 1, "--contact-sheet", sheet)
    assert invoke(monkeypatch, *options, "--reference", a) == 0
    assert json.loads(report.read_text())["failed_checks"] == []
    assert invoke(monkeypatch, *options, "--reference", b) == 1
    assert json.loads(report.read_text())["failed_checks"] == ["min_psnr", "min_ms_ssim", "max_delta_e", "exact"]
    with Image.open(sheet) as img:
        img.verify()
    assert invoke(monkeypatch, "seams", "--candidate", a) == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="uses macOS ColorSync Display P3")
def test_device_fixture_gps_icc(tmp_path):
    fixtures.prepare_photos(tmp_path)
    for size in ("384x256", "1024x1024"):
        _, meta = quality.load_rgb_f32(tmp_path / f"wildlife_{size}.png")
        assert meta["has_gps"] and meta["has_icc"]
        assert "P3" in meta["icc_description"]


@pytest.mark.parametrize("tiers", [[], ["unknown"], ["studio", "studio"], ["studio", "reference"]])
def test_require_all_selected_models(tmp_path, tiers):
    with pytest.raises(ValueError):
        fixtures.verify_models(tmp_path, tiers)


def test_catalog_detects_same_length_corruption(tmp_path, monkeypatch):
    path = tmp_path / "tiny"
    path.write_bytes(b"abc")
    monkeypatch.setattr(fixtures, "MODELS", {"studio": {"filename": path.name, "bytes": 3, "sha256": fixtures.sha256(path)}})
    fixtures.verify_models(tmp_path, ["studio"])
    path.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="SHA-256"):
        fixtures.verify_models(tmp_path, ["studio"])


def test_catalog_and_product_facts():
    root = fixtures.ROOT
    facts = json.loads((root / "config/public-product-facts.json").read_text())
    model = facts["model"]
    assert fixtures.CATALOG["hostingRepo"] == model["packagedHostRepo"]
    assert fixtures.CATALOG["upstreamModel"]["bakedTimestepCount"] == model["bakedTimestepCount"]
    assert [m["id"] for m in fixtures.CATALOG["models"]] == [t["id"] for t in model["tiers"]] == ["kandinsky-sr2-studio"]
    assert fixtures.MODELS["reference"]["id"] == "kandinsky-sr2-reference"
    for entry in model["tiers"]:
        catalog = fixtures.MODELS[entry["id"].removeprefix("kandinsky-sr2-")]
        assert catalog["activationHeapMiB"] == entry["activationHeapMiB"]
        assert round(catalog["bytes"] / 1e9, 2) == entry["downloadSizeGB"]
        assert catalog["downloadURL"] == f"https://huggingface.co/{model['packagedHostRepo']}/resolve/main/{catalog['filename']}"
        assert len(bytes.fromhex(catalog["sha256"])) == 32


def test_inspect_crops_the_injected_error_at_whole_pixels(monkeypatch, tmp_path, capsys):
    reference = np.full((1024, 1024, 3), 0.5, np.float32)
    candidate = reference.copy()
    candidate[600:640, 200:240, 0] = 0.9
    paths = {}
    for name, array in (("candidate", candidate), ("reference", reference)):
        paths[name] = tmp_path / f"{name}.f32"
        array.transpose(2, 0, 1).tofile(paths[name])
    out = tmp_path / "crops"
    base = ["inspect", "--reference", paths["reference"]]
    assert invoke(monkeypatch, *base, "--candidate", paths["candidate"], "--out-dir", out) == 0
    report = json.loads((out / "inspection.json").read_text())
    first = report["regions"][0]
    assert not report["identical"]
    assert first["x"] <= 200 and first["x"] + 128 >= 240 and first["y"] <= 600 and first["y"] + 128 >= 640
    # Every retained crop overlaps the only damaged area, so clean areas are never padded in.
    assert all(region["mean_delta_e"] > 0 for region in report["regions"])
    with Image.open(out / first["file"]) as sheet:
        assert sheet.size == (1552, 512)
    assert invoke(monkeypatch, *base, "--candidate", paths["reference"], "--out-dir", tmp_path / "same") == 0
    same = json.loads((tmp_path / "same/inspection.json").read_text())
    assert same["identical"] and same["regions"] == []
    with pytest.raises(SystemExit):
        invoke(monkeypatch, *base, "--candidate", paths["candidate"], "--out-dir", out)
