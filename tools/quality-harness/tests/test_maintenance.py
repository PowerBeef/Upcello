"""Exercise destructive modes only in disposable, isolated project trees."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import maintenance as m


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    monkeypatch.setattr(m, "ROOT", root)
    monkeypatch.setattr(m.subprocess, "check_output", lambda *args, **kwargs: b"")
    return root


def write(path, data=b"pixels", stamp=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (stamp, stamp))
    return path


def suite(root, name, stamp=100, **flags):
    folder = root / "golden-dumps" / name / "suite"
    row = {"exact_checks": {tag: True for tag in ("studio_768", "studio_512", "reference_768", "reference_512")}}
    for key in m.OUTPUTS:
        path = write(folder / "chart" / f"{key}.f32")
        row[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    report = dict(complete=True, passed=True, require_exact=True,
                  cli_sha256={"candidate": "release"}, scenes={"chart": row})
    write(folder / "results.json", json.dumps({**report, **flags}).encode(), stamp)
    return folder


def test_qc_preserves_latest_receipts_and_fixtures(project, capsys):
    old = suite(project, "old-20260101", stamp=50)
    latest = suite(project, "new-20260101")
    raw = [write(old / "scene" / name) for name in ("dump.bin", "proof.png", "input.f32")]
    retained = [write(old / name) for name in ("summary.md", "1-control.jsonl", "test.log", "report.json")]
    retained += [write(project / name) for name in ("golden-dumps/prepared/tile.f32",
                 "golden-dumps/golden_tile_arch_x4_c4.npz", "Models/packed/studio.upcello",
                 "golden-dumps/unsorted/portrait.png", "benchmarks/results.csv")]
    m.main(["storage"])
    m.main(["prune-qc"])
    assert all(p.exists() for p in raw)
    assert "Preview only" in capsys.readouterr().out
    m.main(["prune-qc", "--apply"])
    assert all(not p.exists() for p in raw)
    assert all(p.exists() for p in retained)
    assert len(list(latest.rglob("*.f32"))) == 7
    assert (old / "results.json").exists()
    assert m.qc_plan(project, []) == []


def test_qc_ignores_incomplete_linked_newer_and_pinned_runs(project):
    suite(project, "baseline-20260201")
    suite(project, "failed-20260101", passed=False)
    suite(project, "pending-20260101", complete=False)
    suite(project, "newer-20260202", stamp=40, require_exact=False)
    write(suite(project, "pinned-20260101").parent / ".keep")
    write(suite(project, "busy-20260101") / "active.f32", stamp=120)
    write(suite(project, "partial-20260101").parent / "grid/results.json", b'{"complete":false}')
    write(suite(project, "unknown-20260101").parent / "grid/results.json", b'{"runs":[]}')
    linked = suite(project, "link-20260101")
    outside = write(project / "photos/private.png")
    (linked / "linked.png").symlink_to(outside)
    (project / "golden-dumps/other-20260101").symlink_to(outside.parent)
    assert m.qc_plan(project, ["failed-20260101", "pending-20260101"]) == []
    assert outside.exists()


def test_qc_requires_a_verified_surviving_suite(project):
    old = suite(project, "old-20260101", require_exact=False)
    assert m.qc_plan(project, []) == []
    latest = suite(project, "latest-20260102")
    write(latest / "chart/candidate_512.f32", b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        m.main(["prune-qc", "--apply"])
    assert len(list(old.rglob("*.f32"))) == 7


def test_legacy_requires_explicit_dated_name(project):
    suite(project, "latest-20260102")
    path = write(project / "golden-dumps/legacy-20260101/dump.bin")
    assert m.qc_plan(project, []) == []
    assert m.qc_plan(project, ["legacy-20260101"]) == [path]
    for name in ("../Models", "prepared", ".", "/tmp/foo-20260101", "missing-20260101"):
        with pytest.raises(ValueError):
            m.qc_plan(project, [name])
    m.main(["prune-qc", "--legacy-run", "legacy-20260101", "--apply"])
    assert not path.exists()


def test_clean_keeps_products_and_never_follows_symlinks(project):
    derived = project / "build/DerivedData"
    cache = write(derived / "Build/Intermediates.noindex/module.o")
    swift = write(project / "Packages/UpcelloRuntime/.build/out/ModuleCache.noindex/a.pcm")
    control = project / "build/benchmarks/studio-20260101/control"
    probe = write(control / "build/DerivedData/SDKExplicitPrecompiledModules/b.pcm")
    product = write(derived / "Build/Products/Release/upcello")
    binary = write(control / "upcello")
    other = write(project / "private/ModuleCache.noindex/document")
    (project / "build/OfflineQC").symlink_to(other.parent.parent)
    (derived / "SDKStatCaches.noindex").symlink_to(other.parent)
    m.main(["clean"])
    assert all(p.exists() for p in (cache, swift, probe))
    m.main(["clean", "--apply"])
    assert not any(p.exists() for p in (cache, swift, probe))
    assert all(p.exists() for p in (product, binary, other))
    assert not m.caches(project)


def test_tracked_file_stops_entire_cleanup(project, monkeypatch):
    first = write(project / "build/DerivedData/ModuleCache.noindex/a")
    tracked = write(project / "build/OfflineQC/SDKStatCaches.noindex/b")
    monkeypatch.setattr(m.subprocess, "check_output", lambda *a, **kw: os.fsencode(tracked.relative_to(project)))
    with pytest.raises(ValueError, match="tracked"):
        m.main(["clean", "--apply"])
    assert first.exists() and tracked.exists()


def test_shared_blocks_are_counted_only_once(project):
    p = write(project / "frame.png", b"abcdefgh" * 2048)
    other = project / "copy.png"
    other.hardlink_to(p)
    links = Counter()
    n = p.stat().st_blocks * 512
    assert m.size(p, links, removing=True) == 0
    assert m.size(other, links, removing=True) == n
    links.clear()
    assert m.size(other, links) + m.size(p, links) == n


def test_invalid_flags_cannot_delete(project):
    path = write(project / "build/DerivedData/ModuleCache.noindex/a")
    for argv in [["storage", "--apply"], ["clean", "--app"], ["clean", "--apply", "--legacy-run", "bad"]]:
        with pytest.raises(SystemExit):
            m.main(argv)
    assert path.exists()
