"""Audit and pool balanced sustained export rounds without loading a model."""
import argparse
import json
from pathlib import Path

from fixtures import sha256
from sustained import analyze, summarize


def pool(folders):
    baseline = None
    requests = set()
    runs, rounds = [], []
    orders = (["control", "candidate", "candidate", "control"],
              ["candidate", "control", "control", "candidate"])
    for folder in folders:
        report = json.loads((folder / "results.json").read_text())
        if report["complete"] is not True or report["passed"] is not True:
            raise ValueError(f"Unfinished or failed comparison in {folder}")
        identity = {key: report[key] for key in (
            "tier", "hardware", "macos", "input_sha256", "model_sha256", "cli_sha256", "metallib_sha256"
        )}
        if baseline is None:
            baseline = identity
        if identity != baseline:
            raise ValueError(f"Hardware, OS, inputs or builds changed in {folder}")
        rows = report["runs"]
        labels = [row["build"] for row in rows]
        if labels not in orders:
            raise ValueError(f"Invalid build order in {folder}")
        for i, row in enumerate(rows, 1):
            png = folder / f"{i}-{row['build']}.png"
            events = [json.loads(line) for line in png.with_suffix(".jsonl").read_text().splitlines()]
            measured = analyze(events, report["tier"])
            if Path(events[-1]["result"]["outputPath"]).name != png.name:
                raise ValueError(f"Wrong event log for {png}")
            request = events[0]["requestID"]
            if request in requests:
                raise ValueError(f"Repeated export in {folder}")
            requests.add(request)
            if any(row[key] != value for key, value in measured.items()):
                raise ValueError(f"Timings differ from the event log for {png}")
            if sha256(png) != row["png_sha256"]:
                raise ValueError(f"PNG hash mismatch for {png}")
        rounds.append(dict(first=labels[0], **summarize(rows)))
        runs.extend(rows)

    if not rounds or 2 * sum(r["first"] == "control" for r in rounds) != len(rounds):
        raise ValueError("Supply equal numbers of control-first and candidate-first rounds")
    if len({row["png_sha256"] for row in runs}) != 1:
        raise ValueError("PNG bytes differ across rounds")
    # Keep the sign relative to the control even when the candidate runs first.
    deltas = []
    for i in range(0, len(runs), 2):
        pair = {row["build"]: row["wall_ms"] for row in runs[i:i + 2]}
        deltas.append(pair["candidate"] - pair["control"])
    return dict(**baseline, rounds=rounds, exports=len(runs), png_sha256=runs[0]["png_sha256"],
                paired_wall_delta_ms=deltas, **summarize(runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="Original sustained output directories")
    args = parser.parse_args()
    try:
        print(json.dumps(pool(args.folders), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
