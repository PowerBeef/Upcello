"""Record host state that can distort GPU timings. Never loads a model."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

# Builds and other engine hosts compete for the GPU, memory bandwidth or thermal headroom.
BUSY = ("upcello", "upcello-reference-qc", "Upcello", "xcodebuild", "swift-frontend", "xctrace")


def probe(*argv: str) -> str:
    try:
        return subprocess.check_output(argv, text=True, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""


def find(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1) if match else None


def host_conditions() -> dict:
    """Unknown readings stay null, so a missing probe is never reported as a good state."""
    def number(pattern, text):
        value = find(pattern, text)
        return None if value is None else int(value)

    return {
        "power_source": find(r"drawing from '([^']+)'", probe("pmset", "-g", "batt")),
        "low_power_mode": number(r"lowpowermode\s+(\d+)", probe("pmset", "-g")),
        "thermal_pressure": number(r"thermalpressurelevel\s+(\d+)",
                                   probe("notifyutil", "-g", "com.apple.system.thermalpressurelevel")),
        "memory_pressure": number(r"(\d+)", probe("sysctl", "-n", "kern.memorystatus_vm_pressure_level")),
        "load_1m": round(os.getloadavg()[0], 2),
    }


def concerns(host: dict) -> list[str]:
    found = []
    if host["power_source"] not in (None, "AC Power"):
        found.append(f"Running on {host['power_source']}")
    if host["low_power_mode"]:
        found.append("Low Power Mode is on")
    if host["thermal_pressure"]:
        found.append(f"Thermal pressure level {host['thermal_pressure']} (0 is nominal)")
    if (host["memory_pressure"] or 1) > 1:
        found.append(f"Memory pressure level {host['memory_pressure']} (1 is normal)")
    found.extend(f"No reading for {key}" for key, value in host.items() if value is None)
    return found


def competing() -> list[str]:
    return [name for name in BUSY if probe("pgrep", "-x", name).strip()]


def validation_enabled() -> list[str]:
    return [f"{key} is set" for key in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")
            if os.getenv(key) not in (None, "", "0")]


def inspect_host(cli: Path | None) -> dict:
    host = host_conditions()
    issues = concerns(host) + [f"{name} is running" for name in competing()] + validation_enabled()
    report = {"host": host, "issues": issues}
    if cli is None or not cli.is_file():
        issues.append("Missing Studio CLI. Run ./scripts/dev.sh cli")
        return report
    try:
        result = json.loads(probe(str(cli.resolve()), "doctor", "--json"))["result"]
        report["device"] = {key: result.get(key) for key in ("deviceName", "physicalMemoryGiB", "eligible")}
        if not result.get("eligible"):
            issues.append("Unsupported hardware for Studio")
        if result.get("activeLeaseOwner"):
            issues.append("Another process holds the engine lease")
    except (KeyError, TypeError, ValueError):
        issues.append("The CLI doctor returned no usable report")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path)
    state = inspect_host(parser.parse_args().cli)
    state["ready"] = not state["issues"]
    print(json.dumps(state, indent=2))
    raise SystemExit(0 if state["ready"] else 1)
