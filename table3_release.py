"""Package a reproducible aggregate and verify the metrics from their window-level evidence."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

PLATFORMS = ("weibo", "rednote", "twitter")
FIELDS = ["platform", "event_id", "stance", "status", "parent_event", "p_support",
          "p_oppose", "p_uncertain", "p_no_stance"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def export_labels(audit_path, output):
    """Enable replication of forecasts on CPUs using the published frozen labels."""
    output.mkdir(parents=True, exist_ok=True)
    rows = read_csv(audit_path)
    for platform in PLATFORMS:
        keep = [{"event_id": r["event_id"], "stance": r["stance"]} for r in rows
                if r["platform"] == platform and r["stance"] != ""]
        write_csv(output / f"{platform}.csv", ["event_id", "stance"], keep)


def verify_scores(row):
    pairs = row["predictions"]
    if len(pairs) != row["windows"]:
        raise ValueError("Scored window count disagrees with predictions.")
    if pairs:
        y = [r["observed"] for r in pairs]
        residual = sum(abs(v - r["predicted"]) for v, r in zip(y, pairs))
        denom = (0.0 if max(y) - min(y) <= 1e-12 else sum(abs(v - fmean(y)) for v in y))
        expected = [residual / len(y), residual / denom if denom else None]
    else:
        expected = [None, None]
    for key, value in zip(("MAE", "RAE"), expected):
        actual = row[key]
        if ((actual is None) != (value is None)
                or value is not None and not math.isclose(value, actual, rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError(f"{key} disagrees with stored forecasts: {actual} vs {value}")


def verify_run(run):
    protocol = run["window_protocol"]
    for rows in protocol["eligible_windows"].values():
        previous_end = -math.inf
        for w in rows:
            if not (previous_end <= w["start"] < w["end"] and w["n_authors"] >= 3
                    and w["n_threads"] >= 2 and w["n_scored"] >= w["n_authors"]
                    and -1 <= w["target"] <= 1):
                raise ValueError("Invalid support or interval in a group target.")
            previous_end = w["end"]
    truth = {w["start"]: w["target"] for w in protocol["eligible_windows"]["test"]}
    for name, row in run["rows"].items():
        verify_scores(row)
        if "deduplicated" in row:
            verify_scores(row["deduplicated"])
        starts = [p["start"] for p in row["predictions"]]
        if name not in ("full_confirmed", "no_bot_confirmed") and starts != list(truth):
            raise ValueError(f"{name} did not score the common test set")
        if any(truth[p["start"]] != p["observed"] for p in row["predictions"]):
            raise ValueError("A stored target disagrees with its eligible group.")


def pack(args):
    all_rows, counts, runs = [], {}, {}
    kept = {"support": "1", "oppose": "-1", "explicit_uncertainty": "0"}
    for platform in PLATFORMS:
        run = json.loads((args.runs / f"{platform}.json").read_text())
        verify_run(run)
        if run["input_sha256"]["labels"] != digest(args.labels / f"{platform}.csv"):
            raise ValueError("Run labels differ from classifier output.")
        rows = read_csv(args.labels / f"{platform}.audit.csv")
        if len({r["event_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate event in stance audit.")
        if any(r["stance"] != kept.get(r["status"], "") for r in rows):
            raise ValueError("Inconsistent stance and audit decision.")
        all_rows.extend(dict(platform=platform, **r) for r in rows)
        counts[platform] = dict(Counter(r["status"] for r in rows))
        runs[platform] = run
    args.output.mkdir(parents=True, exist_ok=True)
    audit_path = args.output / "context_stances.csv"
    write_csv(audit_path, FIELDS, all_rows)
    payload = {"schema_version": 2,
               "target": "Next nonoverlapping window of comparable group expressions on review fairness",
               "reference": "Qwen3-8B contextual automatic stance, not human ground truth",
               "source": {"repository": "https://github.com/CarrieLLx/MIDSim",
                          "revision": "4e8ba215c3793d8466ee92c485b19a64f8adb679"},
               "stance_audit": {"path": audit_path.name, "sha256": digest(audit_path),
                                "rows": len(all_rows), "counts": counts},
               "label_model": {"model": "Qwen/Qwen3-8B-MLX-4bit",
                               "revision": "383413e909f3bc5303ce195ebbdf0339c5a1a2a3",
                               "current_post_tokens": 2048, "strictly_earlier_parent_tokens": 80},
               "forecast_text_features": {"model": "google-bert/bert-base-multilingual-cased",
                   "revision": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8", "dimension": 768},
               "contact_audit_by_platform": json.loads(args.contacts.read_text()),
               "excluded_datasets": ["Kpop tour rumor", "campus power bank restrictions"], "runs": runs}
    (args.output / "table3.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    exp = subs.add_parser("labels")
    exp.add_argument("--audit", type=Path, default=Path("results/context_stances.csv"))
    exp.add_argument("--out", required=True, type=Path)
    release = subs.add_parser("pack")
    for name in ("runs", "labels", "contacts", "output"):
        release.add_argument("--" + name, required=True, type=Path)
    check = subs.add_parser("check")
    check.add_argument("file", nargs="?", type=Path, default=Path("results/table3.json"))
    args = parser.parse_args()
    if args.mode == "labels":
        export_labels(args.audit, args.out)
    elif args.mode == "pack":
        pack(args)
    else:
        content = json.loads(args.file.read_text())
        if digest(args.file.parent / content["stance_audit"]["path"]) != content["stance_audit"]["sha256"]:
            raise ValueError("Stance audit hash does not match the release.")
        for platform, run in content["runs"].items():
            verify_run(run)
            print(platform, run["status"], run["window_protocol"]["split_support"]["test"])


if __name__ == "__main__":
    main()
