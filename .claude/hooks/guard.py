#!/usr/bin/env python3
"""Claude Code PreToolUse guard for Upcello's inference, evidence and release boundaries.

Reads one hook event on stdin and prints a decision only when a rule applies. This catches the
usual command forms. It is a reminder with a prompt, not a sandbox. Standard library only.
"""
import json
import os
import re
import subprocess
import sys

# An optional interpreter and leading assignments, then a script by relative or absolute path.
SCRIPT = r"(?:^|[\s;&|(/\"'])(?:%s)[\"']?"
QUALITY = SCRIPT % r"quality_eval\.sh" + r"\s+(oracle|photo|attention|reference|sustained|study)(?=\s|$)"
DEV = SCRIPT % r"dev\.sh" + r"\s+(live-test|bench)(?=\s|$)"
HARNESS = SCRIPT % r"attention_qc\.py|reference_qc\.py|sustained\.py|benchmark\.py|study\.py" + r"(?=\s|$)"
DEVICE = SCRIPT % r"ios_device_verify\.sh" + r"(?=\s|$)"
CLI = SCRIPT % r"upcello|upcello-reference-qc" + r"\s+(upscale|preview|batch|bench(?:-dit|-vae|-tile)?|mcp)(?=\s|$)"
CLI_VARIABLE = r"\$\{?\w+\}?[\"']?\s+(?:upscale|bench-dit|bench-vae|bench-tile)(?=\s|$)"
PACKER = r"(?:upcello_packer(?:\.cli)?|upcello-pack)\s+(?:pack|golden|eval)(?=\s|$)"
LIVE_ENV = r"(?:TEST_RUNNER_)?UPCELLO_RUN_LIVE_\w+=[\"']?1"
UI_TEST = r"xcodebuild\b.*UITests\b.*\btest(?:-without-building)?\b"
CLEANUP = SCRIPT % r"dev\.sh" + r"\s+(?:clean|prune-qc)\b.*--apply\b"
INFERENCE = [QUALITY, DEV, HARNESS, DEVICE, CLI, CLI_VARIABLE, PACKER, LIVE_ENV, UI_TEST]
MODEL_FREE = r"(?:^|\s)(?:--dry-run|--help|-h)(?=\s|$)"
READERS = r"\s*(?:git|grep|rg|sed|awk|cat|head|tail|less|ls|find|wc|echo|printf|diff|shellcheck|ruff|bash\s+-n)\b"
RELEASE = [SCRIPT % r"release_(?:ios|macos)\.sh" + r"(?=\s|$)",
           r"\bnotarytool\s+submit\b", r"\baltool\b.*--upload", r"\bgh\s+release\s+(?:create|upload|edit|delete)\b",
           r"\bhf\s+(?:upload|upload-large-folder|repos?)\b"]
ASC_READS = {"list", "view", "get", "status", "doctor", "search", "docs", "validate", "version", "download", "help"}
# An idle MCP server is not a model run, so match active inference subcommands only.
ACTIVE = re.compile(r"(?:^|/)(upcello|upcello-reference-qc)\s+(?:upscale|preview|batch|bench[\w-]*)(?=\s|$)"
                    r"|quality-harness/(attention_qc|reference_qc|sustained|benchmark|study)\.py(?=\s|$)")
HEREDOC = re.compile(r"^(?P<line>.*)<<-?\s*[\"']?(?P<tag>\w+)[\"']?(?P<rest>.*)\n(?:.*\n)*?\s*(?P=tag)[ \t]*$", re.M)


def drop_heredocs(command):
    """Text written to a file or fed to Python is not a command. Shell input still is."""
    def keep(match):
        if re.search(r"(?:^|[\s;&|/])(?:ba|z)?sh\b", match["line"]):
            return match[0]
        return match["line"] + match["rest"]
    return HEREDOC.sub(keep, command)


def segments(command):
    """Split on shell separators so a reader such as grep never hides a real run beside it."""
    joined = drop_heredocs(command).replace("\\\n", " ")
    return [part for part in re.split(r"&&|\|\||[;|\n]|(?<!>)&(?!>)", joined) if part.strip()]


def runs_inference(command):
    for part in segments(command):
        if re.match(READERS, part) or re.search(MODEL_FREE, part):
            continue
        if any(re.search(pattern, part) for pattern in INFERENCE):
            return True
    return False


def mutates_app_store(part):
    match = re.search(r"(?:^|[\s/])asc\s+(.*)", part)
    if not match:
        return False
    verbs = []
    for word in match[1].split():
        if word.startswith("-"):
            break
        verbs.append(word)
    return not ASC_READS.intersection(verbs)


def is_release(command):
    for part in segments(command):
        if re.match(READERS, part) or re.search(MODEL_FREE, part):
            continue
        if any(re.search(pattern, part) for pattern in RELEASE) or mutates_app_store(part):
            return True
    return False


def running_engines():
    try:
        listing = subprocess.run(["/bin/ps", "-axo", "args="], stdout=subprocess.PIPE, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = (ACTIVE.search(line) for line in listing.decode(errors="replace").splitlines())
    return sorted({match[1] or f"{match[2]}.py" for match in found if match})


def check_bash(command, engines=running_engines):
    if is_release(command):
        return "ask", "This signs, uploads or publishes. AGENTS.md needs explicit confirmation for each release action."
    if any(re.search(CLEANUP, part) for part in segments(command) if not re.match(READERS, part)):
        return "ask", "This permanently deletes local caches or QC images. Review the preview without --apply first."
    if not runs_inference(command):
        return None
    active = engines()
    if active:
        return "deny", (f"{', '.join(active)} is already running. Two model processes exceed this 16 GiB Mac's "
                        "working set and invalidate timings. Wait for it to finish.")
    timed = re.search(r"dev\.sh[\"']?\s+bench|sustained|study|\bbench\b", command)
    if timed and re.search(r"MTL_(?:DEBUG_LAYER|SHADER_VALIDATION)=[\"']?[1-9]", command):
        return "deny", "Metal validation distorts timing. Run validation separately with verify-upcm or runtime-test."
    return "ask", "This runs real model inference on the GPU. AGENTS.md requires your approval for each run."


def check_path(path, project):
    root = os.path.realpath(project)
    rel = os.path.relpath(os.path.realpath(path), root)
    if rel.startswith(".."):
        return None
    parts = rel.split(os.sep)
    if parts[0] == "Upcello.xcodeproj":
        return "deny", "Upcello.xcodeproj is generated. Edit project.yml, then run ./scripts/dev.sh regenerate."
    if parts[0] == "Models" or rel == "golden-dumps/golden_tile_arch_x4_c4.npz":
        return "deny", "Model containers and the golden oracle are verified by hash and must not be edited."
    if rel.startswith("benchmarks/baselines/") and os.path.exists(path):
        return "ask", "Baselines are historical receipts. Add a new file instead of changing a recorded measurement."
    return None


def check_tests(tool, tool_input):
    if tool.endswith(("__test_device", "__build_run_device")) or "UITests" in json.dumps(tool_input):
        return "ask", "Device and UI tests can upscale with an installed model. AGENTS.md requires your approval."
    return None


def decide(event, engines=running_engines):
    tool, tool_input = event.get("tool_name", ""), event.get("tool_input") or {}
    project = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd()
    if tool == "Bash":
        return check_bash(tool_input.get("command", ""), engines)
    if tool in ("Edit", "Write", "NotebookEdit"):
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        # In a worktree the project variable keeps the original folder, so prefer the live directory.
        return check_path(path, project) or check_path(path, event.get("cwd") or project)
    if tool.startswith("mcp__"):
        return check_tests(tool, tool_input)
    return None


if __name__ == "__main__":
    decision = decide(json.load(sys.stdin))
    if decision:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": decision[0],
                                                 "permissionDecisionReason": decision[1]}}))
