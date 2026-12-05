"""Group consensus over a predeclared duration or count of incoming expressive events."""
from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from evaluation import load_dataset, load_labels, paired_metrics


CANDIDATES = [("hours", n) for n in (3, 6, 12, 24, 48)] + [
    ("expressions", n) for n in (6, 12, 24, 48)]


@dataclass(frozen=True)
class Sample:
    start: float
    end: float
    forecast_hours: float  # Known at start; for a volume horizon this is a prefix-only duration proxy.
    n_scored: int
    n_authors: int
    n_threads: int
    target: float | None
    n_expressions: int


def expressed(data):
    return sorted((e for e in data["events"] if e["has_text"]), key=lambda e: (e["time"], e["id"]))


def split_bounds(events, observation_end):
    times = [e["time"] for e in events]
    if not times:
        raise ValueError("No expressive events.")
    train_cut = times[math.ceil(len(times) * 0.6) - 1]
    test_cut = times[math.ceil(len(times) * 0.8) - 1]
    return (times[0], train_cut, test_cut, math.nextafter(observation_end, math.inf))


def schedule(times, start, stop, unit, width):
    """Never cut a timestamp batch. Start times depend on raw arrivals, never on labels."""
    if not math.isfinite(width) or width <= 0 or (unit == "expressions" and int(width) != width):
        raise ValueError("Window width must be positive; counts must also be integral.")
    if unit == "hours":
        s = math.ceil(start / width) * width
        while s + width <= stop:
            if s > times[0]:
                yield s, s + width, width
            s += width
    elif unit == "expressions":
        s = start
        i, last = bisect_left(times, s), bisect_left(times, stop)
        while i + width <= last:
            last_time = times[i + width - 1]
            j = bisect_right(times, last_time, i + width, last)
            end = math.nextafter(last_time, math.inf)
            if i > 0:  # Keep the initial batch as observable history.
                # Estimate elapsed duration for time-based internals solely from the
                # most recent width observed expressions. The target horizon is a count.
                before = max(0, i - width - 1)
                duration = max(1 / 3600, (times[i - 1] - times[before]) * width / max(i - 1 - before, 1))
                yield s, end, duration
            i, s = j, end
    else:
        raise ValueError(f"Unknown window unit: {unit}")


def signatures(data):
    sig = {}
    for e in expressed(data):
        if not isinstance(e.get("text"), str) or not e["text"].strip():
            raise ValueError("For the duplicate sensitivity check supply the raw local expressive texts.")
        sig[e["id"]] = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", e["text"]).casefold()).strip()
    return sig


def measure(rows, labels, start, end, forecast_hours, *, dedup=None):
    groups = defaultdict(lambda: defaultdict(list))
    authors, seen = set(), set()
    used = 0
    for e in rows:
        if e["id"] not in labels:
            continue
        if dedup is not None:
            signature = dedup[e["id"]]
            if signature in seen:
                continue
            seen.add(signature)
        user, discussion = e["user"], e["thread"]
        authors.add(user)
        groups[discussion][user].append(labels[e["id"]])
        used += 1
    target = None
    if len(authors) >= 3 and len(groups) >= 2:
        target = fmean(fmean(fmean(xs) for xs in users.values()) for users in groups.values())
    return Sample(start, end, forecast_hours, used, len(authors), len(groups), target, len(rows))


def windows(events, times, labels, bounds, candidate, dedup=None):
    for s, end, h in schedule(times, *bounds, *candidate):
        rows = events[bisect_left(times, s):bisect_left(times, end)]
        yield measure(rows, labels, s, end, h, dedup=dedup)


def describe(samples, n_labels):
    valid = [w for w in samples if w.target is not None]
    kept = sum(w.n_scored for w in valid)
    return {"scheduled": len(samples), "eligible": len(valid), "scored_in_eligible": kept,
            "scored_in_split": n_labels, "coverage": kept / n_labels if n_labels else 0.0}


def plan_windows(data, labels, *, dedup=None, candidates=CANDIDATES):
    events = expressed(data)
    times = [e["time"] for e in events]
    bounds = split_bounds(events, max(e["time"] for e in data["events"]))
    spans = list(zip(bounds, bounds[1:]))
    n_labels = [sum(e["id"] in labels for e in events if a <= e["time"] < b) for a, b in spans[:2]]
    choices = []
    for candidate in candidates:
        splits = [list(windows(events, times, labels, span, candidate)) for span in spans[:2]]
        train, valid = [describe(x, n) for x, n in zip(splits, n_labels)]
        # Compare coverage in the weaker development split, then pooled development
        # coverage, then validation support. No held-out direction/count/value is inspected.
        supported = train["eligible"] >= 2 and valid["eligible"] >= 1
        rank = (supported, min(train["coverage"], valid["coverage"]),
                train["scored_in_eligible"] + valid["scored_in_eligible"],
                valid["eligible"], train["eligible"])
        choices.append((rank, candidate, splits, {"unit": candidate[0], "width": candidate[1],
                                                  "train": train, "validation": valid}))
    ranked = max(choices, key=lambda r: r[0])
    _, selected, dev, _ = ranked
    audit = {"time_boundaries_h": bounds[:3], "development_comparison": [c[3] for c in choices],
             "selected": {"unit": selected[0], "width": selected[1]},
             "minimum_support": {"authors": 3, "discussions": 2},
             "selection_supported": bool(ranked[0][0])}
    held = list(windows(events, times, labels, spans[2], selected))
    split = {name: [w for w in rows if w.target is not None]
             for name, rows in zip(("train", "validation", "test"), [*dev, held])}
    audit["split_support"] = {}
    for name, rows, (a, b) in zip(split, [*dev, held], spans):
        messages = [e for e in events if a <= e["time"] < b]
        scored = [e for e in messages if e["id"] in labels]
        audit["split_support"][name] = {
            **describe(rows, len(scored)), "expressions": len(messages),
            "scored_authors_in_split": len({e["user"] for e in scored}),
            "scored_discussions_in_split": len({e["thread"] for e in scored})}
    audit["test_schedule"] = [{"start": w.start, "end": w.end, "forecast_hours": w.forecast_hours}
                              for w in held]
    # Public evidence for rescoring alternative readings, separate from the inputs to
    # the forecasters. Omit text, source identifiers, and individual timestamps.
    held_messages = [e for e in events if e["time"] >= bounds[2]]
    assignment = locate_windows(held_messages, {w.start: w for w in held})
    audit["heldout_membership"] = [
        {"id": e["id"], "user": e["user"], "thread": e["thread"], "origin": assignment.get(e["id"])}
        for e in held_messages]
    audit["eligible_windows"] = {name: [vars(w) for w in rows] for name, rows in split.items()}
    if dedup is not None:
        sensitive = list(windows(events, times, labels, spans[2], selected, dedup=dedup))
        audit["test_deduplicated"] = [vars(w) for w in sensitive if w.target is not None]
    return split, audit


def locate_windows(events, samples):
    """Assign expressive labels to exact half-open training intervals."""
    starts = sorted(samples)
    result = {}
    for e in events:
        i = bisect_right(starts, e["time"]) - 1
        if i >= 0 and e["time"] < samples[starts[i]].end:
            result[e["id"]] = starts[i]
    return result


def run(data, raw, labels, *, epochs=8, seed=7, contacts=(), unigo_checkpoint=None):
    from benchmark import benchmark

    def identity(d):
        return [(e["id"], e["time"], e["user"], e["thread"], e["has_text"]) for e in d["events"]]
    if data["platform"] != raw["platform"] or identity(data) != identity(raw):
        raise ValueError("The raw text and embedding datasets must correspond event by event.")
    split, audit = plan_windows(data, labels, dedup=signatures(raw))
    result = {"platform": data["platform"], "window_protocol": audit,
              "target_source": "automatic_stances", "rows": {}}
    if not audit["selection_supported"] or not audit["test_schedule"]:
        result["status"] = "insufficient_group_windows"
        return result
    result.update(benchmark(data, labels, epochs=epochs, seed=seed, contacts=contacts,
                            unigo_checkpoint=unigo_checkpoint, target_source="automatic_stances",
                            group_split=split, test_horizons={w["start"]: w["forecast_hours"]
                                                             for w in audit["test_schedule"]}))
    result["window_hours"] = audit["selected"]["width"] if audit["selected"]["unit"] == "hours" else None
    result["status"] = "evaluated" if split["test"] else "insufficient_group_windows"
    without_repeats = {w["start"]: w["target"] for w in audit["test_deduplicated"]}
    for row in result["rows"].values():
        common = [p for p in row["predictions"] if p["start"] in without_repeats]
        row["deduplicated"] = paired_metrics([p["start"] for p in common],
                                             [p["predicted"] for p in common], without_repeats)
    return result


def main():
    import torch
    from benchmark import file_sha, read_contacts
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "raw", "labels", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--contacts", type=Path)
    p.add_argument("--unigo-checkpoint", type=Path)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = load_dataset(args.data)
    labels = load_labels(args.labels, data["events"], allow_empty=True)
    result = run(data, load_dataset(args.raw), labels, epochs=args.epochs, seed=args.seed,
                 contacts=read_contacts(args.contacts, data["events"]), unigo_checkpoint=args.unigo_checkpoint)
    result["input_sha256"] = {k: file_sha(getattr(args, k)) for k in ("data", "raw", "labels")}
    result["input_sha256"]["contacts"] = file_sha(args.contacts) if args.contacts else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
