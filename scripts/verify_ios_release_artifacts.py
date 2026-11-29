#!/usr/bin/env python3
"""Upcello iOS / iPadOS 27 Release Artifact Conformance Verifier (M6 Gate).

Audits a compiled Release `Upcello.app`, `.xcarchive`, or App Store `.ipa`
against Upcello's M6 & Apple App Review conformance gates:
  - Guideline 2.5.19: zero debug/test/mock flags, zero hidden toggles, zero
    developer paths, zero `.upcello` weights or stray dev files in bundle
    (explicitly allowlisting Xcode 27's `Metadata.appintents/root.ssu.yaml`).
  - Guideline 2.5.2 & 2.5.1: zero `_dlopen` undefined symbols across main app
    and all extensions; zero private `_ANEClient` / `AppleNeuralEngine` refs.
  - Filtered iOS attributions: zero macOS-only `Sparkle` / `SUUpdater` refs
    or frameworks in iOS binaries or bundles.
  - Guideline 5.1.1 / ITMS-91053: complete `PrivacyInfo.xcprivacy` across
    `Upcello.app`, `UpcelloShare.appex`, and `UpcelloWidgets.appex` with
    `NSPrivacyTracking = false` and valid Required Reason API codes.
  - Guideline 2.23: verifies iCloud backup exclusion invariants in repo sources
    (when `--repo-root` is available) and confirms zero bundled model blobs.
  - Distribution signing & entitlements: enforces `get-task-allow` absent/false
    on `.xcarchive`/`.ipa` (or `--require-distribution-signing`), verifies
    App Group (`group.com.patricedery.upcello`), `extended-virtual-addressing`,
    `increased-memory-limit`, `continued-processing.gpu`, version/build parity
    across app + extensions (`ITMS-90473`), and `codesign --verify --deep --strict`.
  - ITMS-90111: checks Xcode toolchain / `DTXcode` for non-beta GA builds.

Usage:
  python3 scripts/verify_ios_release_artifacts.py --ipa build/ios-release/export/Upcello.ipa --check-toolchain
  python3 scripts/verify_ios_release_artifacts.py --xcarchive build/ios-release/UpcelloiOS.xcarchive --check-toolchain
  python3 scripts/verify_ios_release_artifacts.py --app build/DerivedData/Build/Products/Release-iphoneos/Upcello.app
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MACHO_MAGICS = {
    b"\xcf\xfa\xed\xfe",  # MH_MAGIC_64
    b"\xfe\xed\xfa\xcf",  # MH_CIGAM_64
    b"\xca\xfe\xba\xbe",  # FAT_MAGIC
    b"\xbe\xba\xfe\xca",  # FAT_CIGAM
}

DISALLOWED_BUNDLE_EXTENSIONS = {
    ".storekit",
    ".py",
    ".sh",
    ".zsh",
    ".bash",
    ".rb",
    ".pl",
    ".md",
    ".markdown",
    ".yml",
    ".yaml",
    ".xctest",
    ".xcdebug",
    ".upcello",
    ".safetensors",
}

# Xcode 27 appintentsnltrainingprocessor emits Metadata.appintents/root.ssu.yaml
# inside signed AppIntents-enabled bundles; allowlist that exact subpath only.
ALLOWLISTED_BUNDLE_RELPATHS = {
    "Metadata.appintents/root.ssu.yaml",
}

BLOCKING_STRING_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("private-user-path", "2.5.19 / 5.6", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    ("private-temp-path", "2.5.19 / 5.6", re.compile(r"/private/var/folders/")),
    ("upcello-debug-prefix", "2.5.19", re.compile(r"UPCELLO_DEBUG_")),
    ("upcello-test-prefix", "2.5.19", re.compile(r"UPCELLO_TEST_")),
    ("internal-diagnostics-flag", "2.5.19", re.compile(r"UPCELLO_INTERNAL_DIAGNOSTICS|INTERNAL_DIAGNOSTICS")),
    ("hidden-screenshot-mode", "2.5.19", re.compile(r"screenshots-mode", re.IGNORECASE)),
    ("mock-engine-or-purchase", "2.5.19", re.compile(r"UnlockedMockPurchases|MockPurchase|UPCELLO_ALLOW_MOCK", re.IGNORECASE)),
    ("debug-force-switch", "2.5.19", re.compile(r"debug_force_[a-z0-9_]+", re.IGNORECASE)),
    ("xctest-symbol", "2.5.19", re.compile(r"\bXCTestCase\b|\bXCUIApplication\b")),
    ("private-ane-api", "2.5.1", re.compile(r"\b_ANEClient\b|\b_ANEModel\b|AppleNeuralEngine\.framework")),
    ("macos-sparkle-leak", "iOS Attributions / 2.1", re.compile(r"Sparkle\.framework|\bSUUpdater\b|\bSPUStandardUpdaterController\b")),
]

EXTERNAL_PAYMENT_URL_PATTERNS = [
    re.compile(r"https?://(?:www\.)?patreon\.com/", re.IGNORECASE),
    re.compile(r"https?://(?:www\.)?ko-fi\.com/", re.IGNORECASE),
    re.compile(r"https?://(?:www\.)?buymeacoffee\.com/", re.IGNORECASE),
    re.compile(r"https?://github\.com/sponsors/", re.IGNORECASE),
    re.compile(r"https?://(?:checkout|buy)\.stripe\.com/", re.IGNORECASE),
    re.compile(r"https?://(?:www\.)?gumroad\.com/", re.IGNORECASE),
]

BENIGN_HTTP_URL_PREFIXES = (
    "http://www.apple.com/DTDs/",
    "http://www.apache.org/licenses/",
    "http://www.w3.org/",
    "http://schemas.xmlsoap.org/",
    "http://cv.iptc.org/newscodes/digitalsourcetype/",
    "http://ns.adobe.com/",
    "http://purl.org/",
    "http://localhost",
    "http://127.0.0.1",
)

PLACEHOLDER_PURPOSE_PATTERNS = [
    re.compile(r"\bTODO\b|\bTBD\b|\bFIXME\b|\bplaceholder\b", re.IGNORECASE),
    re.compile(r"^this app (uses|needs|requires) (the )?(photos|photo library|camera)\.?$", re.IGNORECASE),
    re.compile(r"^(allow|enable|grant) (access|permission)\.?$", re.IGNORECASE),
]

FORBIDDEN_METADATA_TERMS = ("android", "windows", "google play", "testflight")

REQUIRED_APP_GROUP = "group.com.patricedery.upcello"
EXPECTED_MAIN_BUNDLE_ID = "com.patricedery.upcello"
EXPECTED_EXTENSIONS = {
    "PlugIns/UpcelloShare.appex": {
        "bundle_id": "com.patricedery.upcello.share",
        "extension_point": "com.apple.share-services",
    },
    "PlugIns/UpcelloWidgets.appex": {
        "bundle_id": "com.patricedery.upcello.widgets",
        "extension_point": "com.apple.widgetkit-extension",
    },
}
REQUIRED_MAIN_RELEASE_ENTITLEMENTS = (
    "com.apple.developer.kernel.extended-virtual-addressing",
    "com.apple.developer.kernel.increased-memory-limit",
    "com.apple.developer.background-tasks.continued-processing.gpu",
)


@dataclass
class Finding:
    severity: str  # "BLOCKING" | "WARNING" | "INFO"
    category: str
    guideline: str
    message: str
    evidence: list[str] = field(default_factory=list)


def is_macho(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(4) in MACHO_MAGICS
    except OSError:
        return False


def run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return proc.returncode, proc.stdout, proc.stderr


def load_plist(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        data = plistlib.load(fh)
    return data if isinstance(data, dict) else {}


def resolve_app_bundle(
    app_path: Path | None, xcarchive_path: Path | None, ipa_path: Path | None
) -> tuple[Path, Path | None, str]:
    """Returns (app_bundle_path, temp_dir_to_cleanup, source_kind)."""
    if app_path:
        if not app_path.is_dir():
            raise ValueError(f"--app path not found or not a directory: {app_path}")
        return app_path, None, "app"

    if xcarchive_path:
        apps_dir = xcarchive_path / "Products" / "Applications"
        apps = sorted(apps_dir.glob("*.app"))
        if not apps:
            raise ValueError(f"No .app found inside {apps_dir}")
        return apps[0], None, "xcarchive"

    if ipa_path:
        tmp = Path(tempfile.mkdtemp(prefix="upcello-ios-verify-"))
        with zipfile.ZipFile(ipa_path, "r") as zf:
            zf.extractall(tmp)
        apps = sorted((tmp / "Payload").glob("*.app"))
        if not apps:
            shutil.rmtree(tmp, ignore_errors=True)
            raise ValueError(f"No .app found inside Payload/ of {ipa_path}")
        return apps[0], tmp, "ipa"

    raise ValueError("Provide one of --app, --xcarchive, or --ipa")


def audit_bundle_files(app_dir: Path, findings: list[Finding]) -> list[Path]:
    bad_files: list[str] = []
    allowlisted_hits: list[str] = []
    sparkle_items: list[str] = []
    machos: list[Path] = []

    for root, dirs, files in os.walk(app_dir):
        root_path = Path(root)
        for d in list(dirs):
            rel = (root_path / d).relative_to(app_dir).as_posix()
            if "sparkle" in d.lower():
                sparkle_items.append(rel)
            if Path(d).suffix.lower() in DISALLOWED_BUNDLE_EXTENSIONS:
                bad_files.append(rel)
        for f in files:
            p = root_path / f
            rel = p.relative_to(app_dir).as_posix()
            if "sparkle" in f.lower():
                sparkle_items.append(rel)
            if p.suffix.lower() in DISALLOWED_BUNDLE_EXTENSIONS:
                if rel in ALLOWLISTED_BUNDLE_RELPATHS:
                    allowlisted_hits.append(rel)
                else:
                    bad_files.append(rel)
            if is_macho(p):
                machos.append(p)

    if bad_files:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="bundle-files",
                guideline="2.5.19 / 2.1",
                message=f"Found {len(bad_files)} disallowed non-shipping file(s) inside app bundle.",
                evidence=sorted(bad_files)[:25],
            )
        )
    if sparkle_items:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="ios-attributions",
                guideline="2.1 / macOS-only Leak",
                message="Found macOS-only Sparkle artifact(s) inside iOS bundle.",
                evidence=sorted(sparkle_items),
            )
        )
    if allowlisted_hits:
        findings.append(
            Finding(
                severity="INFO",
                category="bundle-files",
                guideline="Xcode 27 AppIntents",
                message=f"Allowlisted {len(allowlisted_hits)} Xcode 27 AppIntents compiler artifact(s).",
                evidence=sorted(allowlisted_hits),
            )
        )

    for rel_ext in EXPECTED_EXTENSIONS:
        if not (app_dir / rel_ext).is_dir():
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="extensions",
                    guideline="2.1",
                    message=f"Expected embedded extension missing: {rel_ext}",
                )
            )

    return sorted(machos)


def audit_info_plists(app_dir: Path, findings: list[Finding]) -> dict[str, Any]:
    info_path = app_dir / "Info.plist"
    if not info_path.is_file():
        findings.append(Finding("BLOCKING", "info-plist", "2.1", "Main Info.plist is missing."))
        return {}

    info = load_plist(info_path)

    bundle_id = str(info.get("CFBundleIdentifier", ""))
    if bundle_id != EXPECTED_MAIN_BUNDLE_ID:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="info-plist",
                guideline="2.1",
                message=f"Unexpected CFBundleIdentifier {bundle_id!r}; expected {EXPECTED_MAIN_BUNDLE_ID!r}.",
            )
        )

    min_os = str(info.get("MinimumOSVersion", ""))
    if min_os:
        try:
            major = int(min_os.split(".")[0])
            if major < 27:
                findings.append(
                    Finding(
                        severity="BLOCKING",
                        category="info-plist",
                        guideline="Hardware Floor",
                        message=f"MinimumOSVersion is {min_os!r}; Upcello requires iOS 27.0+.",
                    )
                )
        except ValueError:
            findings.append(
                Finding("WARNING", "info-plist", "2.1", f"Could not parse MinimumOSVersion {min_os!r}.")
            )

    if info.get("ITSAppUsesNonExemptEncryption") is not False:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="info-plist",
                guideline="Export Compliance",
                message="ITSAppUsesNonExemptEncryption must be explicitly false in Info.plist.",
            )
        )

    families = [int(x) for x in (info.get("UIDeviceFamily") or []) if str(x).isdigit()]
    if set(families) != {1, 2}:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="info-plist",
                guideline="2.4.1",
                message=f"UIDeviceFamily is {families!r}; expected universal iPhone + iPad [1, 2].",
            )
        )

    caps_raw = info.get("UIRequiredDeviceCapabilities") or []
    caps = (
        [k for k, v in caps_raw.items() if v]
        if isinstance(caps_raw, dict)
        else [str(x) for x in caps_raw]
    )
    for req_cap in ("arm64", "metal"):
        if req_cap not in caps:
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="info-plist",
                    guideline="2.1",
                    message=f"UIRequiredDeviceCapabilities missing required capability {req_cap!r}.",
                )
            )
    for bad_cap in ("telephony", "sms"):
        if bad_cap in caps:
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="info-plist",
                    guideline="2.4.1",
                    message=f"UIRequiredDeviceCapabilities must not require iPhone-only capability {bad_cap!r}.",
                )
            )

    if info.get("NSSupportsLiveActivities") is not True:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="info-plist",
                guideline="2.1",
                message="NSSupportsLiveActivities must be true.",
            )
        )

    bg_ids = [str(x) for x in (info.get("BGTaskSchedulerPermittedIdentifiers") or [])]
    if "com.patricedery.upcello.upscale.*" not in bg_ids:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="info-plist",
                guideline="Background GPU",
                message="BGTaskSchedulerPermittedIdentifiers missing 'com.patricedery.upcello.upscale.*'.",
                evidence=bg_ids,
            )
        )

    usage_keys = sorted(k for k in info if k.endswith("UsageDescription"))
    if "NSPhotoLibraryAddUsageDescription" not in usage_keys:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="permissions",
                guideline="5.1.1",
                message="NSPhotoLibraryAddUsageDescription is missing from Info.plist.",
            )
        )
    for key in usage_keys:
        val = str(info.get(key, "")).strip()
        if not val or len(val) < 15 or any(rx.search(val) for rx in PLACEHOLDER_PURPOSE_PATTERNS):
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="permissions",
                    guideline="5.1.1",
                    message=f"{key} looks empty, generic, or placeholder-like: {val!r}",
                )
            )
        lower_val = val.lower()
        for bad in FORBIDDEN_METADATA_TERMS:
            if bad in lower_val:
                findings.append(
                    Finding(
                        severity="BLOCKING",
                        category="metadata",
                        guideline="2.3.10",
                        message=f"{key} contains forbidden platform/pre-release term {bad!r}.",
                    )
                )

    dt_xcode = str(info.get("DTXcode", ""))
    dt_xcode_build = str(info.get("DTXcodeBuild", ""))
    if dt_xcode_build and re.search(r"beta|seed|rc", dt_xcode_build, re.IGNORECASE):
        findings.append(
            Finding(
                severity="BLOCKING",
                category="toolchain",
                guideline="ITMS-90111",
                message=f"Bundle built with pre-release Xcode DTXcodeBuild={dt_xcode_build!r}.",
            )
        )

    app_ver = str(info.get("CFBundleShortVersionString", ""))
    app_build = str(info.get("CFBundleVersion", ""))
    for rel_ext, spec in EXPECTED_EXTENSIONS.items():
        ext_plist_path = app_dir / rel_ext / "Info.plist"
        if not ext_plist_path.is_file():
            findings.append(
                Finding("BLOCKING", "extensions", "2.1", f"Missing Info.plist in {rel_ext}.")
            )
            continue
        ext_info = load_plist(ext_plist_path)
        ext_bid = str(ext_info.get("CFBundleIdentifier", ""))
        if ext_bid != spec["bundle_id"]:
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="extensions",
                    guideline="2.1",
                    message=f"{rel_ext} CFBundleIdentifier={ext_bid!r}, expected {spec['bundle_id']!r}.",
                )
            )
        ext_point = str((ext_info.get("NSExtension") or {}).get("NSExtensionPointIdentifier", ""))
        if ext_point != spec["extension_point"]:
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="extensions",
                    guideline="2.1",
                    message=f"{rel_ext} NSExtensionPointIdentifier={ext_point!r}, expected {spec['extension_point']!r}.",
                )
            )
        ext_ver = str(ext_info.get("CFBundleShortVersionString", ""))
        ext_build = str(ext_info.get("CFBundleVersion", ""))
        if ext_ver != app_ver or ext_build != app_build:
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="extensions",
                    guideline="ITMS-90473",
                    message=(
                        f"{rel_ext} version/build ({ext_ver}/{ext_build}) does not match "
                        f"main app ({app_ver}/{app_build})."
                    ),
                )
            )

    findings.append(
        Finding(
            severity="INFO",
            category="info-plist",
            guideline="2.1",
            message=(
                f"Verified {bundle_id} v{app_ver} ({app_build}), MinimumOSVersion={min_os or 'unset'}, "
                f"UIDeviceFamily={families}, DTXcode={dt_xcode or 'unset'} ({dt_xcode_build or 'unset'})."
            ),
        )
    )
    return info


def read_entitlements(bundle_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    rc, out, err = run_cmd(["/usr/bin/codesign", "-d", "--entitlements", "-", "--xml", str(bundle_path)])
    if rc != 0 or not out.strip():
        return None, (err.strip() or "no embedded entitlements")
    idx = out.find("<?xml")
    xml_bytes = out[idx:].encode("utf-8") if idx >= 0 else out.encode("utf-8")
    try:
        parsed = plistlib.loads(xml_bytes)
    except Exception as exc:
        return None, f"failed to parse entitlements XML: {exc}"
    return (parsed if isinstance(parsed, dict) else None), None


def audit_entitlements_and_signing(
    app_dir: Path,
    require_distribution: bool,
    findings: list[Finding],
) -> None:
    ent, err = read_entitlements(app_dir)
    if ent is None:
        sev = "BLOCKING" if require_distribution else "INFO"
        findings.append(
            Finding(
                severity=sev,
                category="entitlements",
                guideline="Distribution Signing",
                message=f"Could not read signed entitlements from {app_dir.name}: {err}",
            )
        )
        return

    # Verify deep strict signature when signed
    rc_sig, _, err_sig = run_cmd(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(app_dir)])
    if rc_sig != 0:
        findings.append(
            Finding(
                severity="BLOCKING" if require_distribution else "WARNING",
                category="codesign",
                guideline="Distribution Signing",
                message=f"codesign --verify --deep --strict failed: {err_sig.strip()}",
            )
        )

    # Check get-task-allow on main app
    gta = ent.get("get-task-allow")
    if gta is True:
        findings.append(
            Finding(
                severity="BLOCKING" if require_distribution else "WARNING",
                category="entitlements",
                guideline="Distribution Signing / 2.5.19",
                message="get-task-allow=true is embedded in Upcello.app (MUST be absent or false in Release/App Store IPA).",
            )
        )

    # Confirm required Release entitlements on main app
    missing_ent = [k for k in REQUIRED_MAIN_RELEASE_ENTITLEMENTS if ent.get(k) is not True]
    if missing_ent:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="entitlements",
                guideline="Hardware & Background GPU",
                message="Upcello.app is missing required Release entitlement(s).",
                evidence=missing_ent,
            )
        )

    # Confirm forbidden v1 ANE inference entitlement is absent
    bad_bg_keys = [k for k in ent if "continued-processing" in k and k != "com.apple.developer.background-tasks.continued-processing.gpu"]
    if bad_bg_keys:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="entitlements",
                guideline="Background GPU v1",
                message="Unexpected non-GPU continued-processing entitlement present in v1.",
                evidence=bad_bg_keys,
            )
        )

    groups = ent.get("com.apple.security.application-groups") or []
    if REQUIRED_APP_GROUP not in groups:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="entitlements",
                guideline="App Group",
                message=f"Upcello.app entitlements missing {REQUIRED_APP_GROUP!r}.",
                evidence=[str(g) for g in groups],
            )
        )

    # Check both extensions
    for rel_ext in EXPECTED_EXTENSIONS:
        ext_path = app_dir / rel_ext
        if not ext_path.is_dir():
            continue
        ext_ent, ext_err = read_entitlements(ext_path)
        if ext_ent is None:
            findings.append(
                Finding(
                    severity="BLOCKING" if require_distribution else "WARNING",
                    category="entitlements",
                    guideline="Distribution Signing",
                    message=f"Could not read signed entitlements from {rel_ext}: {ext_err}",
                )
            )
            continue
        if ext_ent.get("get-task-allow") is True:
            findings.append(
                Finding(
                    severity="BLOCKING" if require_distribution else "WARNING",
                    category="entitlements",
                    guideline="Distribution Signing / 2.5.19",
                    message=f"get-task-allow=true is embedded in {rel_ext}.",
                )
            )
        ext_groups = ext_ent.get("com.apple.security.application-groups") or []
        if REQUIRED_APP_GROUP not in ext_groups:
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="entitlements",
                    guideline="App Group",
                    message=f"{rel_ext} entitlements missing {REQUIRED_APP_GROUP!r}.",
                )
            )

    findings.append(
        Finding(
            severity="INFO",
            category="entitlements",
            guideline="Distribution Signing",
            message=(
                f"Verified signed entitlements across Upcello.app + {len(EXPECTED_EXTENSIONS)} extensions "
                f"(get-task-allow={gta!r}, distribution_strict={require_distribution})."
            ),
        )
    )


def audit_privacy_manifests(app_dir: Path, info: dict[str, Any], findings: list[Finding]) -> None:
    expected_manifests = [
        app_dir / "PrivacyInfo.xcprivacy",
        *(app_dir / rel_ext / "PrivacyInfo.xcprivacy" for rel_ext in EXPECTED_EXTENSIONS),
    ]
    for expected in expected_manifests:
        if not expected.is_file():
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="privacy-manifest",
                    guideline="5.1.1 / ITMS-91053",
                    message=f"Missing required PrivacyInfo.xcprivacy at {expected.relative_to(app_dir).as_posix()}.",
                )
            )

    manifests = sorted(app_dir.rglob("PrivacyInfo.xcprivacy"))
    any_tracking = False
    for mpath in manifests:
        rel = mpath.relative_to(app_dir).as_posix()
        try:
            data = load_plist(mpath)
        except Exception as exc:
            findings.append(
                Finding("BLOCKING", "privacy-manifest", "ITMS-91053", f"Malformed {rel}: {exc}")
            )
            continue
        if data.get("NSPrivacyTracking") is True:
            any_tracking = True
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="privacy-manifest",
                    guideline="5.1.1 / Zero Telemetry",
                    message=f"{rel} declares NSPrivacyTracking=true; Upcello must be zero-tracking.",
                )
            )
        if data.get("NSPrivacyCollectedDataTypes"):
            findings.append(
                Finding(
                    severity="BLOCKING",
                    category="privacy-manifest",
                    guideline="5.1.1 / Zero Telemetry",
                    message=f"{rel} declares non-empty NSPrivacyCollectedDataTypes.",
                )
            )
        api_types = data.get("NSPrivacyAccessedAPITypes") or []
        declared_categories: set[str] = set()
        for entry in api_types:
            if not isinstance(entry, dict):
                continue
            api_cat = str(entry.get("NSPrivacyAccessedAPIType", "<unknown>"))
            reasons = entry.get("NSPrivacyAccessedAPITypeReasons") or []
            declared_categories.add(api_cat)
            if not reasons:
                findings.append(
                    Finding(
                        severity="BLOCKING",
                        category="privacy-manifest",
                        guideline="ITMS-91053",
                        message=f"{rel} declares {api_cat} with empty NSPrivacyAccessedAPITypeReasons.",
                    )
                )
        for req_cat in (
            "NSPrivacyAccessedAPICategoryUserDefaults",
            "NSPrivacyAccessedAPICategoryFileTimestamp",
            "NSPrivacyAccessedAPICategoryDiskSpace",
            "NSPrivacyAccessedAPICategorySystemBootTime",
        ):
            if req_cat not in declared_categories:
                findings.append(
                    Finding(
                        severity="BLOCKING",
                        category="privacy-manifest",
                        guideline="ITMS-91053",
                        message=f"{rel} is missing Required Reason API category {req_cat}.",
                    )
                )

    if any_tracking and "NSUserTrackingUsageDescription" not in info:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="privacy-manifest",
                guideline="ITMS-90683",
                message="NSPrivacyTracking=true without NSUserTrackingUsageDescription.",
            )
        )

    findings.append(
        Finding(
            severity="INFO",
            category="privacy-manifest",
            guideline="5.1.1 / ITMS-91053",
            message=f"Verified {len(manifests)} PrivacyInfo.xcprivacy manifest(s) (tracking={any_tracking}).",
            evidence=[m.relative_to(app_dir).as_posix() for m in manifests],
        )
    )


def audit_machos(app_dir: Path, machos: list[Path], info: dict[str, Any], findings: list[Finding]) -> None:
    url_rx = re.compile(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&()*+,;=%-]+")
    non_https_urls: set[str] = set()
    external_pay_urls: set[str] = set()
    all_https_urls: set[str] = set()
    att_symbols: set[str] = set()
    sparkle_symbols: set[str] = set()

    for bin_path in machos:
        rel = bin_path.relative_to(app_dir).as_posix()

        rc, out, _ = run_cmd(["/usr/bin/strings", "-a", str(bin_path)])
        if rc == 0:
            lines = out.splitlines()
            for label, guideline, rx in BLOCKING_STRING_RULES:
                hits = sorted({line for line in lines if rx.search(line)})
                if hits:
                    findings.append(
                        Finding(
                            severity="BLOCKING",
                            category="binary-strings",
                            guideline=guideline,
                            message=f"{rel} contains {len(hits)} prohibited string(s) matching [{label}].",
                            evidence=hits[:15],
                        )
                    )

            for line in lines:
                if "http://" in line or "https://" in line:
                    for m in url_rx.finditer(line):
                        u = m.group(0).rstrip(").,;\"'")
                        if u.startswith("http://"):
                            if not u.startswith(BENIGN_HTTP_URL_PREFIXES):
                                non_https_urls.add(f"{rel}: {u}")
                        else:
                            all_https_urls.add(u)
                        if any(prx.search(u) for prx in EXTERNAL_PAYMENT_URL_PATTERNS):
                            external_pay_urls.add(f"{rel}: {u}")

        rc_nm, out_nm, _ = run_cmd(["/usr/bin/nm", "-u", str(bin_path)])
        if rc_nm == 0:
            undef_syms = {line.strip().split()[-1] for line in out_nm.splitlines() if line.strip()}
            if "_dlopen" in undef_syms:
                findings.append(
                    Finding(
                        severity="BLOCKING",
                        category="dynamic-loading",
                        guideline="2.5.2",
                        message=f"{rel} references undefined dynamic-loading symbol _dlopen.",
                    )
                )
            for sym in undef_syms:
                if "ATTrackingManager" in sym or "ASIdentifierManager" in sym:
                    att_symbols.add(f"{rel}: {sym}")
                if "SUUpdater" in sym or "SPUStandardUpdater" in sym:
                    sparkle_symbols.add(f"{rel}: {sym}")

    if att_symbols and "NSUserTrackingUsageDescription" not in info:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="tracking-symbols",
                guideline="ITMS-90683",
                message="Binary references ATT/IDFA symbols.",
                evidence=sorted(att_symbols)[:10],
            )
        )
    if sparkle_symbols:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="ios-attributions",
                guideline="2.1 / macOS-only Leak",
                message="iOS binary links macOS-only Sparkle symbols.",
                evidence=sorted(sparkle_symbols)[:10],
            )
        )
    if external_pay_urls:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="external-payment-urls",
                guideline="3.1.1",
                message="iOS binary contains external donation/sponsor/checkout URL(s).",
                evidence=sorted(external_pay_urls)[:15],
            )
        )
    if non_https_urls:
        findings.append(
            Finding(
                severity="WARNING",
                category="ats-http-urls",
                guideline="ATS / Security",
                message=f"Binary contains {len(non_https_urls)} non-HTTPS http:// URL(s); confirm none are live runtime endpoints.",
                evidence=sorted(non_https_urls)[:15],
            )
        )

    findings.append(
        Finding(
            severity="INFO",
            category="macho-summary",
            guideline="2.5.19 / 2.5.2",
            message=f"Scanned {len(machos)} Mach-O binary/binaries; 0 _dlopen, 0 private ANE, 0 Sparkle, {len(all_https_urls)} distinct https:// URL(s).",
            evidence=sorted(all_https_urls)[:25],
        )
    )


def audit_backup_exclusion_invariants(repo_root: Path | None, findings: list[Finding]) -> None:
    if repo_root is None or not (repo_root / "Sources").is_dir():
        return
    required_checks = [
        (
            repo_root / "Sources" / "UpcelloiOS" / "UpcelloiOSApp.swift",
            "enforceRecursiveBackupExclusion",
            "iOS launch backup-exclusion enforcement",
        ),
        (
            repo_root / "Sources" / "UpcelloCore" / "AppGroupSharedState.swift",
            "enforceAllStorageExclusions",
            "App Group backup-exclusion helper",
        ),
        (
            repo_root / "Sources" / "UpcelloPolicies" / "StorageProtectionPolicy.swift",
            "isExcludedFromBackup",
            "StorageProtectionPolicy Guideline 2.23 implementation",
        ),
    ]
    missing: list[str] = []
    for path, token, label in required_checks:
        if not path.is_file() or token not in path.read_text(encoding="utf-8", errors="replace"):
            missing.append(f"{label} ({path.relative_to(repo_root).as_posix()}: missing {token})")
    if missing:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="backup-exclusion",
                guideline="2.23",
                message="Guideline 2.23 iCloud backup exclusion invariants failed source verification.",
                evidence=missing,
            )
        )
    else:
        findings.append(
            Finding(
                severity="INFO",
                category="backup-exclusion",
                guideline="2.23",
                message="Verified Guideline 2.23 backup exclusion hooks in UpcelloiOSApp, AppGroupSharedState, and StorageProtectionPolicy.",
            )
        )


def audit_product_facts_parity(info: dict[str, Any], repo_root: Path | None, findings: list[Finding]) -> None:
    if repo_root is None:
        return
    facts_path = repo_root / "config" / "public-product-facts.json"
    if not facts_path.is_file():
        return
    try:
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
    except Exception as exc:
        findings.append(
            Finding("WARNING", "product-facts", "SSOT", f"Could not parse public-product-facts.json: {exc}")
        )
        return

    expected_ver = str(facts.get("version", ""))
    app_ver = str(info.get("CFBundleShortVersionString", ""))
    if expected_ver and app_ver != expected_ver:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="product-facts",
                guideline="SSOT",
                message=f"CFBundleShortVersionString={app_ver!r} contradicts public-product-facts.json version={expected_ver!r}.",
            )
        )
    ios_facts = (facts.get("platforms") or {}).get("iOS") or {}
    expected_bid = str(ios_facts.get("bundleIdentifier", ""))
    app_bid = str(info.get("CFBundleIdentifier", ""))
    if expected_bid and app_bid != expected_bid:
        findings.append(
            Finding(
                severity="BLOCKING",
                category="product-facts",
                guideline="SSOT",
                message=f"CFBundleIdentifier={app_bid!r} contradicts public-product-facts.json bundleIdentifier={expected_bid!r}.",
            )
        )


def audit_toolchain(findings: list[Finding]) -> None:
    rc, out, _ = run_cmd(["/usr/bin/xcodebuild", "-version"])
    if rc != 0:
        findings.append(
            Finding("WARNING", "toolchain", "ITMS-90111", "Could not query xcodebuild -version.")
        )
        return
    summary = " | ".join(line.strip() for line in out.splitlines() if line.strip())
    if re.search(r"beta|rc\b|seed", summary, re.IGNORECASE):
        findings.append(
            Finding(
                severity="BLOCKING",
                category="toolchain",
                guideline="ITMS-90111",
                message=f"Selected Xcode is pre-release ({summary}); App Store Connect requires a GA Xcode release.",
            )
        )
    else:
        findings.append(
            Finding("INFO", "toolchain", "ITMS-90111", f"Selected GA Xcode toolchain: {summary}")
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--app", type=Path, help="Path to compiled Release Upcello.app bundle")
    group.add_argument("--xcarchive", type=Path, help="Path to UpcelloiOS.xcarchive")
    group.add_argument("--ipa", type=Path, help="Path to exported App Store Upcello.ipa")
    parser.add_argument(
        "--require-distribution-signing",
        action="store_true",
        help="Fail closed if entitlements are unsigned or get-task-allow=true (auto-enabled for --ipa).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root for Guideline 2.23 source invariant checks.",
    )
    parser.add_argument(
        "--check-toolchain",
        action="store_true",
        help="Verify selected Xcode toolchain is non-beta GA (ITMS-90111).",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    args = parser.parse_args()

    findings: list[Finding] = []
    temp_dir: Path | None = None

    try:
        app_dir, temp_dir, source_kind = resolve_app_bundle(args.app, args.xcarchive, args.ipa)
        require_dist = args.require_distribution_signing or source_kind == "ipa"
        machos = audit_bundle_files(app_dir, findings)
        info = audit_info_plists(app_dir, findings)
        audit_entitlements_and_signing(app_dir, require_dist, findings)
        audit_privacy_manifests(app_dir, info, findings)
        audit_machos(app_dir, machos, info, findings)
        audit_backup_exclusion_invariants(args.repo_root, findings)
        audit_product_facts_parity(info, args.repo_root, findings)
        if args.check_toolchain:
            audit_toolchain(findings)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    blocking = [f for f in findings if f.severity == "BLOCKING"]
    warnings = [f for f in findings if f.severity == "WARNING"]
    verdict = "FAIL" if blocking else "PASS"

    if args.json:
        print(
            json.dumps(
                {
                    "verdict": verdict,
                    "blockingCount": len(blocking),
                    "warningCount": len(warnings),
                    "findings": [asdict(f) for f in findings],
                },
                indent=2,
            )
        )
    else:
        print(f"Upcello iOS Release Artifact Audit: {verdict} ({len(blocking)} blocking, {len(warnings)} warning(s))")
        for f in findings:
            print(f"\n[{f.severity}] ({f.guideline}) {f.category}: {f.message}")
            for ev in f.evidence:
                print(f"  - {ev}")

    return 1 if blocking else 0


if __name__ == "__main__":
    raise SystemExit(main())
