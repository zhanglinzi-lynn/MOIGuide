"""Rescore frozen forecasts against an independent held-out reading without refitting or selecting windows."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from evaluation import paired_metrics
from group_windows import measure


def read_reviews(path, platform):
    reviews = {}
    codes = {"1": 1, "+1": 1, "-1": -1, "0": 0, "abstain": None}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"event_id", "review"}.issubset(reader.fieldnames or ()):
            raise ValueError("Reviews require event_id and review, with an optional platform column.")
        for row in reader:
            if "platform" in row and row["platform"] != platform:
                continue
            event = row["event_id"]
            code = row["review"].strip().lower()
            if event in reviews or code not in codes:
                raise ValueError(f"Duplicate event or invalid review: {event} {code}")
            reviews[event] = codes[code]
    return reviews


def rescore(run, reviews):
    platform = run["platform"]
    protocol = run["window_protocol"]
    membership = protocol["heldout_membership"]
    held = {e["id"] for e in membership}
    if len(held) != len(membership) or set(reviews) != held:
        raise ValueError(f"Require one reading per unique held-out expression: {len(held-set(reviews))} missing, "
                         f"{len(set(reviews)-held)} foreign records.")
    if any(v is not None and v not in (-1, 0, 1) for v in reviews.values()):
        raise ValueError("Invalid expressed stance code.")
    labels = {k: v for k, v in reviews.items() if v is not None}
    spec = protocol["selected"]
    schedule = protocol["test_schedule"]
    origins = [w["start"] for w in schedule]
    if len(set(origins)) != len(origins) or any(
            e["origin"] is not None and e["origin"] not in origins for e in membership):
        raise ValueError("Unknown or duplicate scheduled origin.")
    samples = [measure([e for e in membership if e["origin"] == w["start"]], labels,
                       w["start"], w["end"], w["forecast_hours"]) for w in schedule]
    eligible = {w.start: w.target for w in samples if w.target is not None}
    original = {w["start"]: w["target"] for w in protocol["eligible_windows"]["test"]}
    overlap = [s for s in eligible if s in original]
    result = {"platform": platform, "reference": "supplied held-out stance reviews",
              "selection_supported_in_original_fit": protocol["selection_supported"],
              "selected": spec, "reviewed_expressions": len(reviews), "scored_expressions": len(labels),
              "eligible_windows": [vars(w) for w in samples if w.target is not None],
              "original_eligible": len(original), "common_eligible": len(overlap),
              "gained": sorted(eligible.keys() - original.keys()),
              "lost": sorted(original.keys() - eligible.keys()), "rows": {}}
    forecasts = run.get("scheduled_forecasts", {})
    if forecasts and run["scheduled_test_origins"] != origins:
        raise ValueError("Frozen predictions and their schedule disagree.")
    def from_frozen(key, values, available):
        if len(values) != len(available) or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Missing or invalid preissued forecasts for {key}")
        by_time = dict(zip(available, values))
        supported = [s for s in eligible if s in by_time]
        common = [s for s in overlap if s in by_time]
        row = paired_metrics(supported, [by_time[s] for s in supported], eligible)
        row["common_reviewed"] = paired_metrics(common, [by_time[s] for s in common], eligible)
        row["common_original"] = paired_metrics(common, [by_time[s] for s in common], original)
        return row

    for key, values in forecasts.items():
        result["rows"][key] = from_frozen(key, values, origins)
    contacts = run.get("scheduled_contact_forecasts", {})
    for key in ("full_confirmed", "no_bot_confirmed"):
        if key in contacts:
            result["rows"][key] = from_frozen(key, contacts[key], contacts["origins"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--forecast", "--table3", type=Path, required=True,
                   help="Group-window forecast JSON from one dataset or a bundle keyed by dataset under 'runs'.")
    p.add_argument("--reviews", type=Path, required=True,
                   help="CSV with event_id, review and an optional platform column.")
    p.add_argument("--out", type=Path, required=True, help="Destination for the rescored forecasts.")
    args = p.parse_args()
    forecasts = json.loads(args.forecast.read_text(encoding="utf-8"))
    runs = forecasts["runs"] if "runs" in forecasts else {forecasts["platform"]: forecasts}
    result = {"reference": "Supplied held-out stance reviews.",
              "input_sha256": {k: hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
                               for k in ("forecast", "reviews")},
              "runs": {p: rescore(run, read_reviews(args.reviews, p)) for p, run in runs.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
