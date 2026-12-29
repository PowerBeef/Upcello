"""Check agent guards, controls, preflight and study planning. No model, Metal or network use."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
for folder in ("tools/quality-harness", "scripts", ".claude/hooks"):
    sys.path.insert(0, str(ROOT / folder))
import after_edit
import control
import guard
import preflight
import study
import test_summary

GOOD_HOST = dict(power_source="AC Power", low_power_mode=0, thermal_pressure=0, memory_pressure=1, load_1m=1.0)


def verdict(command, engines=()):
    decision = guard.check_bash(command, lambda: list(engines))
    return decision and decision[0]


@pytest.mark.parametrize("command", [
    "./scripts/dev.sh bench --cases studio", "bash scripts/dev.sh live-test",
    "cd /tmp && ./scripts/quality_eval.sh oracle golden-dumps/x",
    "UPCELLO_STRIP_512=1 ./scripts/quality_eval.sh oracle out", "./scripts/quality_eval.sh sustained --tier studio",
    "./scripts/quality_eval.sh study --control a --label b", "'/a b/scripts/quality_eval.sh' photo in.png",
    "build/DerivedData/Build/Products/Release/upcello upscale a.png -o b.png", "upcello bench-tile m --json",
    '"$control/reference/upcello-reference-qc" bench-tile m', '"$CLI" bench-tile m', "./scripts/ios_device_verify.sh",
    "TEST_RUNNER_UPCELLO_RUN_LIVE_STREAM_TEST=1 xcodebuild test", "grep x log; ./scripts/dev.sh bench",
    "xcodebuild -scheme UpcelloMacUITests -destination platform=macOS test",
    "tools/model-packer/.venv/bin/python -m upcello_packer.cli golden --out x",
    "bash <<'EOF'\n./scripts/dev.sh bench\nEOF",
])
def test_inference_asks_and_never_overlaps(command):
    assert verdict(command) == "ask"
    assert verdict(command, ["upcello"]) == "deny"


@pytest.mark.parametrize("command", [
    "./scripts/dev.sh check", "./scripts/dev.sh quick", "./scripts/dev.sh preflight", "./scripts/dev.sh test",
    "./scripts/dev.sh save-control bench", "./scripts/dev.sh bench --help", "./scripts/dev.sh clean",
    "./scripts/quality_eval.sh sustained-summary a b", "./scripts/quality_eval.sh compare --candidate a --reference b",
    "./scripts/quality_eval.sh inspect --candidate a --reference b --out-dir c", "./scripts/quality_eval.sh prepare",
    "./scripts/quality_eval.sh study --control a --label b --dry-run", "upcello doctor --json", "upcello smoke --bench",
    "grep -rn 'dev.sh bench' docs", "git commit -m 'Tune upcello bench'", "sed -n 1,9p tools/quality-harness/sustained.py",
    "cat > notes.md <<'EOF'\n./scripts/dev.sh bench\nEOF", "asc builds list --app 1", "asc --help",
    "xcodebuild -scheme UpcelloMac test", 'cp -R "$products/upcello" "$control/"',
])
def test_model_free_commands_pass_even_while_an_engine_runs(command):
    assert verdict(command, ["upcello"]) is None


@pytest.mark.parametrize("command", [
    "./scripts/release_ios.sh", "./scripts/release_macos.sh --skip-notarize", "asc builds upload --app 1 --ipa a.ipa",
    "xcrun notarytool submit a.dmg", "gh release create v1", "hf upload org/repo file",
    "./scripts/dev.sh prune-qc --apply", "./scripts/dev.sh clean --apply",
])
def test_release_and_deletion_ask(command):
    assert verdict(command) == "ask"


def test_validation_never_mixes_with_timing():
    assert verdict("MTL_DEBUG_LAYER=1 ./scripts/dev.sh bench") == "deny"
    assert verdict("MTL_DEBUG_LAYER=0 ./scripts/dev.sh bench") == "ask"
    assert verdict("MTL_DEBUG_LAYER=1 upcello verify-upcm m --w8 t") is None


def test_idle_mcp_server_is_not_an_active_model_run(monkeypatch):
    def listing(text):
        monkeypatch.setattr(guard.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, text.encode()))
        return guard.running_engines()

    assert listing("/usr/local/bin/upcello mcp --allow-dir /Users/x/Pictures\n/bin/zsh\n") == []
    assert listing("/a b/Release/upcello bench-tile m\n") == ["upcello"]
    assert listing("python tools/quality-harness/sustained.py --tier studio\n") == ["sustained.py"]


def test_protected_paths(tmp_path):
    def path(name):
        found = guard.check_path(str(tmp_path / name), str(tmp_path))
        return found and found[0]

    baseline = tmp_path / "benchmarks/baselines/m6.json"
    baseline.parent.mkdir(parents=True)
    baseline.write_text("{}")
    assert path("Upcello.xcodeproj/project.pbxproj") == path("Models/packed/a.upcello") == "deny"
    assert path("golden-dumps/golden_tile_arch_x4_c4.npz") == "deny"
    assert path("benchmarks/baselines/m6.json") == "ask"
    assert path("benchmarks/baselines/new.json") is None
    assert path("Sources/UpcelloCore/ModelStore.swift") is path("../elsewhere/Models/a") is None


def test_device_and_ui_test_tools_ask():
    assert guard.check_tests("mcp__MobileBuildMCP__test_device", {})[0] == "ask"
    assert guard.check_tests("mcp__MobileBuildMCP__test_macos", {"scheme": "UpcelloMacUITests"})[0] == "ask"
    assert guard.check_tests("mcp__MobileBuildMCP__test_macos", {}) is None


def test_hook_protocol_and_configuration(tmp_path):
    settings = json.loads((ROOT / ".claude/settings.json").read_text())
    for groups in settings["hooks"].values():
        for hook in (h for group in groups for h in group["hooks"]):
            script = hook["args"][0].replace("${CLAUDE_PROJECT_DIR}", str(ROOT))
            assert Path(script).is_file()
    event = dict(tool_name="Bash", tool_input={"command": "./scripts/release_ios.sh"}, cwd=str(tmp_path))
    run = subprocess.run([sys.executable, str(ROOT / ".claude/hooks/guard.py")], input=json.dumps(event),
                         capture_output=True, text=True, check=True)
    output = json.loads(run.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse" and output["permissionDecision"] == "ask"
    event["tool_input"]["command"] = "git status"
    assert subprocess.run([sys.executable, str(ROOT / ".claude/hooks/guard.py")], input=json.dumps(event),
                          capture_output=True, text=True, check=True).stdout == ""


def test_shared_skills_and_agents_are_loadable():
    shared = sorted(path.name for path in (ROOT / ".agents/skills").iterdir() if path.is_dir())
    assert shared == sorted(path.name for path in (ROOT / ".claude/skills").iterdir())
    files = [ROOT / ".claude/skills" / name / "SKILL.md" for name in shared]
    for path in [*files, *(ROOT / ".claude/agents").glob("*.md")]:
        name = path.parent.name if path.name == "SKILL.md" else path.stem
        header = path.read_text().split("---\n")[1]
        assert f"name: {name}\n" in header and "description: " in header


def test_after_edit_reports_unregistered_swift_and_project_changes(tmp_path):
    (tmp_path / "project.yml").write_text("name: x")
    (tmp_path / "Upcello.xcodeproj").mkdir()
    (tmp_path / "Upcello.xcodeproj/project.pbxproj").write_text("Known.swift")
    source = tmp_path / "Sources/UpcelloCore"
    source.mkdir(parents=True)

    def note(path, tool="Write"):
        path.touch()
        return after_edit.feedback(dict(tool_name=tool, tool_input={"file_path": str(path)}, cwd=str(source)))

    assert "regenerate" in note(source / "New.swift")
    assert note(source / "Known.swift") is None
    assert note(source / "New.swift", tool="Edit") is None
    assert "regenerate" in note(tmp_path / "project.yml")


def test_preflight_flags_bad_and_unknown_state(monkeypatch):
    assert preflight.concerns(GOOD_HOST) == []
    bad = dict(GOOD_HOST, power_source="Battery Power", low_power_mode=1, thermal_pressure=2, memory_pressure=4)
    assert len(preflight.concerns(bad)) == 4
    monkeypatch.setattr(preflight, "probe", lambda *_: "")
    unknown = preflight.host_conditions()
    assert unknown["thermal_pressure"] is None
    assert any("thermal_pressure" in issue for issue in preflight.concerns(unknown))


def fake_build(folder, name, content):
    resources = folder / control.BUNDLE / "Contents/Resources"
    resources.mkdir(parents=True)
    (resources / "UpcelloKernels.metallib").write_bytes(content)
    (folder / "default.metallib").write_bytes(content)
    (folder / name).write_bytes(content)


def test_control_keeps_matching_libraries_and_reports_stale_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(control.subprocess, "check_output", lambda *_, **__: "abc")
    fake_build(tmp_path / control.STUDIO.parent, "upcello", b"studio")
    out = control.save("ff", tmp_path)
    saved = json.loads((out / "control.json").read_text())
    assert saved["studio"]["metallib_sha256"] == control.metallib_sha256(out / "upcello")
    assert saved["reference"] is None and saved["sources_newer_than_build"] == []
    fake_build(tmp_path / control.REFERENCE.parent, "upcello-reference-qc", b"reference")
    shader = tmp_path / control.SOURCES[0] / "Kernel.metal"
    shader.parent.mkdir(parents=True)
    shader.touch()
    later = (tmp_path / control.STUDIO).stat().st_mtime + 60
    os.utime(shader, (later, later))
    saved = json.loads((control.save("next", tmp_path) / "control.json").read_text())
    assert saved["sources_newer_than_build"] == [f"{control.SOURCES[0]}/Kernel.metal"]
    assert saved["reference"]["metallib_sha256"] != saved["studio"]["metallib_sha256"]


def test_incomplete_control_is_never_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(control.subprocess, "check_output", lambda *_, **__: "abc")
    fake_build(tmp_path / control.STUDIO.parent, "upcello", b"studio")
    (tmp_path / control.STUDIO.parent / "default.metallib").unlink()
    with pytest.raises(ValueError, match="Incomplete build"):
        control.save("bad", tmp_path)
    assert not list((tmp_path / "build/controls").glob("*"))
    with pytest.raises(ValueError, match="label"):
        control.save("../escape", tmp_path)


def test_study_runs_exact_images_before_balanced_timing(tmp_path):
    steps = [argv for _, argv in study.plan(tmp_path, tmp_path / "out")]
    assert [argv[0] for argv in steps] == ["attention_qc.py", "sustained.py", "sustained.py", "sustained_summary.py"]
    assert "--require-exact" in steps[0]
    assert ["--candidate-first" in argv for argv in steps[1:3]] == [False, True]
    assert len(study.plan(tmp_path, tmp_path / "out", images_only=True)) == 1


def test_study_refuses_a_busy_host_and_stops_at_the_first_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "check_control", lambda _: None)
    args = argparse.Namespace(control=tmp_path, label="ff", images_only=False, accept_host=False, dry_run=False)
    monkeypatch.setattr(study, "inspect_host", lambda _: {"issues": ["Low Power Mode is on"]})
    with pytest.raises(ValueError, match="Low Power Mode"):
        study.run(args)
    calls = []

    def fail(cmd, **_):
        calls.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(study, "inspect_host", lambda _: {"issues": []})
    monkeypatch.setattr(study.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        study.run(args)
    assert len(calls) == 1 and calls[0][1].endswith("attention_qc.py")


def test_summary_rejects_empty_runs_and_shows_hidden_warnings():
    data = dict(result="Passed", passedTests=2, failedTests=0, skippedTests=1, runtimeWarnings=[
        dict(issueType="Runtime Warning", message="Priority inversion", sourceURL="file:///a/Store.swift#L1")])
    text, ok = test_summary.render(data, "x")
    assert ok and "2 passed, 0 failed, 1 skipped" in text and "Store.swift: Priority inversion" in text
    assert not test_summary.render(dict(data, passedTests=0), "x")[1]
    text, ok = test_summary.render(dict(data, failedTests=1, testFailures=[
        dict(targetName="Core", testIdentifierString="A/b()", failureText="boom")]), "x")
    assert not ok and "FAIL Core/A/b(): boom" in text
