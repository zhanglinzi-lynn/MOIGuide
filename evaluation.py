"""Chronological next-window targets. All times use hours from the dataset origin."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def load_dataset(path):
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    if data.get("schema_version") != 1 or not data.get("events"):
        raise ValueError("Expected a nonempty MOIGuide schema_version=1 dataset.")
    return data


def load_labels(path, events, *, allow_empty=False):
    """Read human-coded expressed stances for one platform's local event IDs."""
    by_id = {event["id"]: event for event in events}
    labels = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"event_id", "stance"}.issubset(reader.fieldnames or ()):
            raise ValueError("Labels must have event_id and stance columns.")
        for row in reader:
            event_id = row["event_id"]
            if event_id not in by_id or event_id in labels:
                raise ValueError(f"Unknown or duplicate event_id: {event_id}")
            value = float(row["stance"])
            if value not in (-1.0, 0.0, 1.0) or not by_id[event_id]["has_text"]:
                raise ValueError(f"Expected an expressed stance (-1, 0, 1) for {event_id}")
            labels[event_id] = value
    if not labels and not allow_empty:
        raise ValueError("The label file contains no coded stances.")
    return labels


def window_targets(events, labels, hours):
    """Map target-window start to the equal-thread mean within [start,start+hours)."""
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Window duration must be positive and finite.")
    grouped = defaultdict(lambda: defaultdict(list))
    for event in events:
        if event["id"] in labels and event["has_text"]:
            index = math.floor(event["time"] / hours)
            grouped[index][event["thread"]].append(labels[event["id"]])
    return {index * hours: fmean(fmean(xs) for xs in by_thread.values())
            for index, by_thread in sorted(grouped.items())}


def observed_references(events):
    """Yield (child, kind, parent) triples resolved within an already filtered history.

    A Twitter event can both reply to and quote a post. The converter preserves
    these individual relations in references; parent alone is its first reference.
    Legacy records with only parent remain usable.
    """
    history = {event["id"]: event for event in events}
    for event in history.values():
        references = event.get("references")
        if references is None:
            links = [(event.get("kind"), event.get("parent"))]
        else:
            links = [(ref.get("kind"), ref.get("event")) for ref in references]
        for kind, target in dict.fromkeys(links):
            parent = history.get(target)
            if parent is not None and parent["time"] <= event["time"]:
                yield event, kind, parent


def visible_edges(events, cutoff):
    """One author pair per distinct dated reference strictly before the forecast origin."""
    history = (event for event in events if event["time"] < cutoff)
    return [(child["user"], parent["user"]) for child, _, parent in observed_references(history)]


def forecast_errors(observed, predicted):
    if not observed or len(observed) != len(predicted):
        raise ValueError("Supply paired observations and predictions for the same windows.")
    if not all(math.isfinite(x) for x in (*observed, *predicted)):
        raise ValueError("All scores must be finite.")
    total_error = sum(abs(o - p) for o, p in zip(observed, predicted))
    mean = fmean(observed)
    # Repeated non-binary fractions may differ from their floating-point mean by an ulp.
    constant = math.isclose(min(observed), max(observed), rel_tol=0.0, abs_tol=1e-12)
    dispersion = 0.0 if constant else sum(abs(o - mean) for o in observed)
    return {"windows": len(observed), "MAE": total_error / len(observed),
            "RAE": total_error / dispersion if dispersion > 0 else None}


def paired_metrics(starts, values, targets):
    if len(starts) != len(values):
        raise ValueError("Forecast count does not match the shared evaluation windows.")
    if not starts:
        return {"windows": 0, "MAE": None, "RAE": None, "predictions": []}
    truth = [targets[s] for s in starts]
    return {**forecast_errors(truth, values), "predictions": [
        {"start": s, "observed": y, "predicted": float(p)} for s, y, p in zip(starts, truth, values)]}


def scenario_metrics(consensus_runs, opinions_runs, entry=0, reference=1.0, alpha=0.1):
    """Equations 9–10 on aligned simulated runs; undefined denominators yield None.

    For mu we estimate V_t across independent runs at each t and use the
    trapezoidal mean of exp(-alpha * gap) over the integer simulation grid.
    """
    import numpy as np
    phi = np.asarray(consensus_runs, dtype=float)
    x = np.asarray(opinions_runs, dtype=float)
    if phi.ndim != 2 or x.ndim != 3 or phi.shape != x.shape[:2] or min(x.shape) == 0:
        raise ValueError("Expect consensus [runs, rounds+1] and opinions [runs, rounds+1, users].")
    if not np.isfinite(phi).all() or not np.isfinite(x).all():
        raise ValueError("Simulated trajectories must be finite.")
    def shrink(start, end):
        valid = start != 0
        return (float(np.mean(1 - end[valid] / start[valid])) if valid.any() else None,
                int(valid.sum()))
    eta, eta_n = shrink(abs(phi[:, 0] - reference), abs(phi[:, -1] - reference))
    zeta, zeta_n = shrink(abs(x[:, 0] - phi[:, 0, None]), abs(x[:, -1] - phi[:, -1, None]))
    mu = None
    if 0 <= entry < phi.shape[1] - 1 and len(phi) > 1:
        v_start = float(np.var(phi[:, entry]))
        if v_start > 0:
            curve = np.exp(-alpha * abs(phi[:, entry:] - reference)).mean(axis=0)
            area = (curve[:-1] + curve[1:]).mean() / 2
            mu = float(area * (1 - np.var(phi[:, -1]) / v_start))
    return {"mean_eta": eta, "defined_eta_runs": eta_n, "mean_individual_zeta": zeta,
            "defined_zeta_user_runs": zeta_n, "mu": mu}
