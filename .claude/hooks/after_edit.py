#!/usr/bin/env python3
"""Claude Code PostToolUse feedback after an edit. Fast, file-scoped and silent when clean."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def lint(argv):
    if not shutil.which(argv[0]):
        return None
    try:
        run = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return run.stdout.strip()[-3000:] if run.returncode else None


def feedback(event):
    path = Path((event.get("tool_input") or {}).get("file_path") or "")
    root = Path(event.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or ".").resolve()
    while root != root.parent and not (root / "project.yml").is_file():
        root = root.parent
    if not path.is_file() or not path.resolve().is_relative_to(root):
        return None
    if path.suffix == ".py":
        return lint(["ruff", "check", "--quiet", "--select", "E9,F", str(path)])
    if path.suffix == ".sh":
        return lint(["shellcheck", "-S", "warning", str(path)])
    if path.name == "project.yml":
        return "project.yml changed. Run ./scripts/dev.sh regenerate and review the generated diff."
    rel = path.resolve().relative_to(root)
    if event.get("tool_name") == "Write" and path.suffix == ".swift" and rel.parts[0] in ("Sources", "Tests"):
        project = root / "Upcello.xcodeproj/project.pbxproj"
        if project.is_file() and path.name not in project.read_text(errors="replace"):
            return f"{rel} is not in the Xcode project yet. Run ./scripts/dev.sh regenerate before building."
    return None


if __name__ == "__main__":
    note = feedback(json.load(sys.stdin))
    if note:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}))
