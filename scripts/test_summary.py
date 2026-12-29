"""Condense `xcresulttool get test-results summary` JSON from stdin into a short report."""
import json
import sys


def render(data: dict, source: str) -> tuple[str, bool]:
    passed, failed, skipped = (data.get(key, 0) for key in ("passedTests", "failedTests", "skippedTests"))
    lines = [f"{data.get('result', 'Unknown')}: {passed} passed, {failed} failed, {skipped} skipped ({source})"]
    for failure in data.get("testFailures", []):
        where = f"{failure.get('targetName', '?')}/{failure.get('testIdentifierString', failure.get('testName', '?'))}"
        lines.append(f"  FAIL {where}: {failure.get('failureText', '').strip()}")
    for warning in data.get("runtimeWarnings", []):
        place = warning.get("sourceURL", "").rsplit("/", 1)[-1].split("#")[0]
        lines.append(f"  {warning.get('issueType', 'Runtime Warning')} {place}: {warning.get('message', '').strip()}")
    # A run with no executed tests is not evidence, even if Xcode reports success.
    return "\n".join(lines), failed == 0 and passed > 0


if __name__ == "__main__":
    text, ok = render(json.load(sys.stdin), sys.argv[1] if len(sys.argv) > 1 else "result bundle")
    print(text)
    sys.exit(0 if ok else 1)
