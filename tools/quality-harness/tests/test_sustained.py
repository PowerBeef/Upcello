"""Test the sustained export harness without opening Metal or a model."""
import argparse
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sustained


def trace():
    def event(kind, t, **fields):
        return dict(command="upscale", requestID="test", event=kind, elapsed_ms=t, **fields)

    events = [event("started", 0), event("model_loading", 4)]
    for i in range(1, 26):
        events.append(event("tile_completed", 100 + i * 1000, tileGpuMilliseconds=999,
                            completedTiles=i, totalTiles=25))
    events.append(event("output_published", 25130))
    result = dict(tierID=3, heapMiB=768, totalTiles=25, tileRows=5, tileColumns=5, scale=4, creativity=4,
                  format="png", bitDepth=8, inputWidth=1024, inputHeight=1024, outputWidth=4096,
                  outputHeight=4096, totalGpuMilliseconds=24976, tilingGpuMilliseconds=12,
                  totalWallMilliseconds=25126, psoArchiveHit=True)
    return events + [event("result", 25131, ok=True, result=result)]


def test_per_tile_times_and_buffered_control():
    events = trace()
    metrics = sustained.analyze(events, "reference")
    assert metrics["startup_estimate_ms"] == 97
    assert metrics["stage_gpu_ms"] is None
    assert metrics["non_gpu_ms"] == 150
    assert metrics["first_row_ms"] == metrics["last_row_ms"] == metrics["steady_ms"] == 999
    for event in events:
        event["elapsed_ms"] = 25131
    buffered = sustained.analyze(events, "reference")
    assert buffered["startup_estimate_ms"] is None and buffered["tile_intervals_ms"] is None
    assert buffered["wall_ms"] == metrics["wall_ms"]


def test_model_stage_totals_and_older_controls():
    events = trace()
    result = events[-1]["result"]
    result.update(vaeEncGpuMilliseconds=2000, ditGpuMilliseconds=20000, vaeDecGpuMilliseconds=2964)
    control = dict(build="control", **sustained.analyze(events, "reference"))
    assert control["stage_gpu_ms"] == dict(vaeEnc=2000, dit=20000, vaeDec=2964, tiling=12)
    candidate = dict(control, build="candidate", stage_gpu_ms=dict(control["stage_gpu_ms"], dit=18000),
                     steady_ms=950)
    summary = sustained.summarize([control, candidate])
    assert summary["wall_change_pct"] == 0
    assert summary["steady_change_pct"] == pytest.approx(100 * (950 / 999 - 1))
    assert summary["dit_change_pct"] == pytest.approx(-10)
    assert "dit_change_pct" not in sustained.summarize([dict(control, stage_gpu_ms=None), candidate])


@pytest.mark.parametrize("bad", [None, -1, 0, float("nan"), 19999])
def test_incomplete_or_invalid_model_stage(bad):
    events = trace()
    events[-1]["result"].update(vaeEncGpuMilliseconds=2000, ditGpuMilliseconds=bad,
                                vaeDecGpuMilliseconds=2964)
    with pytest.raises(ValueError, match="stage"):
        sustained.analyze(events, "reference")


@pytest.mark.parametrize("problem", ["partial", "request", "order", "nan", "heap", "total", "clock", "tier"])
def test_invalid_receipts(problem):
    events = trace()
    if problem == "partial":
        events.pop()
    elif problem == "request":
        events[3]["requestID"] = "stale"
    elif problem == "order":
        events[3]["completedTiles"] = 1
    elif problem == "nan":
        events[7]["tileGpuMilliseconds"] = float("nan")
    elif problem == "heap":
        events[-1]["result"]["heapMiB"] = 512
    elif problem == "total":
        events[-1]["result"]["totalGpuMilliseconds"] += 999
    elif problem == "clock":
        events[6]["elapsed_ms"] = 0
    with pytest.raises(ValueError):
        sustained.analyze(events, "studio" if problem == "tier" else "reference")


@pytest.mark.parametrize("mismatch", [False, True])
def test_sustained_reverses_order_and_fails_on_any_png_change(monkeypatch, tmp_path, mismatch):
    args = argparse.Namespace(cli=tmp_path / "new", control_cli=tmp_path / "old", tier="studio",
                              input=tmp_path / "input", models_dir=tmp_path, out_dir=tmp_path / "runs")
    Image.new("RGB", (1024, 1024)).save(args.input, format="PNG")
    for path in (args.cli, args.control_cli):
        path.write_bytes(path.name.encode())
    calls = []

    def fake_export(cli, model, tier, source, output):
        calls.append(cli.name)
        return dict(wall_ms=100 if cli == args.control_cli else 90, gpu_ms=80, steady_ms=3, stage_gpu_ms=None,
                    png_sha256="changed" if mismatch and len(calls) == 3 else "same")

    monkeypatch.setattr(sustained, "verify_models", lambda *_: None)
    monkeypatch.setattr(sustained, "export", fake_export)
    hardware = dict(eligible=True, deviceName="Test GPU", physicalMemoryGiB=16)
    monkeypatch.setattr(sustained.subprocess, "check_output", lambda _: json.dumps(dict(ok=True, result=hardware)))
    if mismatch:
        with pytest.raises(SystemExit, match="PNG bytes differ"):
            sustained.run(args)
    else:
        sustained.run(args)
    assert calls == ["old", "new", "new", "old"]
    report = json.loads((args.out_dir / "results.json").read_text())
    assert report["complete"] and report["passed"] == (not mismatch)
    assert report["wall_change_pct"] == pytest.approx(-10)
