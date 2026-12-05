"""Run the Table 3 models at identical historical origins and retain auditable predictions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from classical_baselines import CLASSICAL_GRIDS, predict_classical
from evaluation import forecast_errors, load_dataset, load_labels, paired_metrics, window_targets
from forecast_ablations import fit_moi_rows
from group_windows import locate_windows
from neural_baselines import fit_neural_baseline
from stance_estimator import fit_text_stances
from train import synthetic_series, text_inputs


def read_contacts(path, events):
    if path is None:
        return []
    by_id = {e["id"]: e for e in events}
    contacts = []
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        fields = {"event_id", "bot", "recipient", "thread", "time", "known_at", "stance"}
        if not fields.issubset(rows.fieldnames or ()):
            raise ValueError(f"Contact CSV needs {sorted(fields)}")
        for row in rows:
            for key in ("time", "known_at", "stance"):
                row[key] = float(row[key])
                if not math.isfinite(row[key]):
                    raise ValueError("Nonfinite contact field")
            event = by_id.get(row["event_id"])
            key = row["event_id"], row["bot"], row["recipient"], row["thread"]
            if (event is None or row["time"] != event["time"] or row["thread"] != event["thread"]
                    or row["known_at"] < row["time"] or abs(row["stance"]) > 1
                    or row["bot"] != event["user"] or key in seen or row["bot"] == row["recipient"]):
                raise ValueError(f"Invalid or duplicate contact: {key}")
            seen.add(key)
            contacts.append(row)
    return contacts


def split_windows(events, labels, hours, observed_until=None):
    """Use complete, nonoverlapping, labelled windows with earlier expressive history."""
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Window width must be positive and finite.")
    if not any(e["has_text"] for e in events):
        raise ValueError("The dataset has no expressive events.")
    last = max(e["time"] for e in events)
    end = last if observed_until is None else observed_until
    if not math.isfinite(end) or end < last:
        raise ValueError("Observation end must cover every supplied event.")
    first = min(e["time"] for e in events if e["has_text"])
    targets = window_targets(events, labels, hours)
    eligible = [s for s in targets if first < s and s + hours <= end]
    if len(eligible) < 3:
        raise ValueError(f"Only {len(eligible)} complete labelled windows with history; need separate training, validation, and test windows.")
    n = min(int(len(eligible) * 0.6), len(eligible) - 2)
    v = max(1, int(len(eligible) * 0.2))
    return targets, eligible[:n], eligible[n:n+v], eligible[n+v:]


def benchmark(data, labels, *, hours=6, epochs=8, seed=7, contacts=(), bert_dir=None,
              unigo_checkpoint=None, observed_until=None, target_source="external_annotations", group_split=None,
              test_horizons=None):
    if epochs < 1:
        raise ValueError("Epochs must be positive.")
    events = data["events"]
    if group_split is None:
        targets, train, valid, test = split_windows(events, labels, hours, observed_until)
        end = train[-1] + hours
        valid_end = valid[-1] + hours
        train_bins = {math.floor(start / hours) for start in train}
        train_ids = {e["id"] for e in events if math.floor(e["time"] / hours) in train_bins}
        group_fit, horizon_hours, topic_targets = None, {}, None
    else:
        train, valid, test = [[w.start for w in group_split[k]] for k in ("train", "validation", "test")]
        group_fit = {w.start: w for k in ("train", "validation") for w in group_split[k]}
        topic_targets = {t: w.target for t, w in group_fit.items()}
        horizon_hours = {w.start: w.forecast_hours for rows in group_split.values() for w in rows}
        targets = {**topic_targets, **{w.start: w.target for w in group_split["test"]}}
        end, valid_end = group_fit[train[-1]].end, group_fit[valid[-1]].end
        train_ids = locate_windows(events, {s: group_fit[s] for s in train})
    # Only pre-holdout labels reach fitting and epoch/parameter selection.
    learn_labels = {e["id"]: labels[e["id"]] for e in events
                    if e["time"] < valid_end and e["id"] in labels}
    dim, source, model_id, encode = text_inputs(data, bert_dir)
    train_labels = {k: v for k, v in learn_labels.items() if k in train_ids}
    stances = fit_text_stances(data, train_labels, end, dim=dim, encode=encode)
    # Forecast all complete scheduled test windows before applying the group eligibility
    # filter. Only the forecast origin and the prefix-known duration proxy enter fitting.
    origins = list(test_horizons) if test_horizons is not None else test
    if test_horizons is not None:
        horizon_hours.update(test_horizons)
    positions = {s: i for i, s in enumerate(origins)}
    scheduled_predictions = {}
    def score_next(name, forecasts):
        if len(forecasts) != len(origins):
            raise ValueError("Missing scheduled forecast.")
        if test_horizons is not None:
            scheduled_predictions[name] = list(map(float, forecasts))
        return paired_metrics(test, [forecasts[positions[s]] for s in test], targets)

    scores, details = {}, {}
    for name, options in CLASSICAL_GRIDS.items():
        def run(starts, params):
            return [predict_classical(name, events, s, stances, params=params, seed=seed,
                                      author_balanced=group_split is not None) for s in starts]
        selected = min(options, key=lambda opt: forecast_errors(
            [targets[s] for s in valid], run(valid, opt))["MAE"])
        scores[name] = score_next(name, run(origins, selected))
        details[name] = {"selected": selected, "candidates": options}
    for name in ("sinn", "unigo"):
        predictor = fit_neural_baseline(name, data, learn_labels, train, valid, hours=hours,
                                       epochs=epochs, seed=seed, stances=stances,
                                       unigo_checkpoint=unigo_checkpoint if name == "unigo" else None,
                                       group_fit=group_fit)
        scores[name] = score_next(name, [predictor.predict(s, horizon_hours.get(s)) for s in origins])
        details[name] = predictor.metadata
    predictions, metadata = fit_moi_rows(
        data, learn_labels, train, valid, origins, hours=hours, epochs=epochs, seed=seed,
        dim=dim, encode=encode, stances=stances, contacts=contacts, lrs=(0.05, 0.02, 0.01),
        topic_targets=topic_targets, horizon_hours=horizon_hours)
    for name in ("full", "user_only", "no_human", "fixed_network"):
        scores[name] = score_next(name, predictions[name])
    if group_split is not None:
        constant = fmean(targets[t] for t in train)
        scores["training_mean"] = score_next("training_mean", [constant] * len(origins))
        details["training_mean"] = {"train_windows": len(train), "constant": constant}
    eligible = set(test)
    mask = [i for i, audit in enumerate(metadata["test_origin_audits"])
            if origins[i] in eligible and audit["confirmed_contacts_used"] > 0]
    subset = [origins[i] for i in mask]
    for key, row in (("full", "full_confirmed"), ("no_bot", "no_bot_confirmed")):
        scores[row] = paired_metrics(subset, [predictions[key][i] for i in mask], targets)
    details["moiguide"] = metadata
    result = {"platform": data["platform"], "target_source": target_source,
            "embedding_source": source, "encoder": model_id or data.get("encoder_revision"),
            "embedding_dim": dim, "window_hours": hours if group_split is None else None, "epochs": epochs, "seed": seed,
            "observation_end": max(e["time"] for e in events) if observed_until is None else observed_until,
            "split": {"train": train, "validation": valid, "test": test}, "confirmed_subset": subset,
            "scored_events": len(labels), "model_settings": details, "rows": scores}
    if test_horizons is not None:
        result["scheduled_test_origins"] = origins
        result["scheduled_forecasts"] = scheduled_predictions
        confirmed = [i for i, v in enumerate(metadata["test_origin_audits"]) if v["confirmed_contacts_used"] > 0]
        result["scheduled_contact_forecasts"] = {
            "origins": [origins[i] for i in confirmed],
            "full_confirmed": [predictions["full"][i] for i in confirmed],
            "no_bot_confirmed": [predictions["no_bot"][i] for i in confirmed]}
    return result


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--data", type=Path)
    group.add_argument("--toy", action="store_true")
    p.add_argument("--labels", type=Path)
    p.add_argument("--contacts", type=Path, help="Verified contacts and their evidence-availability times.")
    p.add_argument("--target-source", choices=("adjudicated_stances", "automatic_stances"))
    p.add_argument("--hours", default=6.0, type=float)
    p.add_argument("--observed-until", type=float)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--bert-dir", type=Path)
    p.add_argument("--unigo-checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.toy:
        if args.labels or args.target_source:
            p.error("--toy supplies its own synthetic labels")
        data, labels = synthetic_series()
        target = "synthetic_smoke_test"
    else:
        if not args.labels or not args.target_source:
            p.error("Real data require --labels and --target-source.")
        data = load_dataset(args.data)
        labels = load_labels(args.labels, data["events"])
        target = args.target_source
    contacts = read_contacts(args.contacts, data["events"])
    result = benchmark(data, labels, hours=args.hours, epochs=args.epochs, seed=args.seed,
                       contacts=contacts, bert_dir=args.bert_dir, unigo_checkpoint=args.unigo_checkpoint,
                       observed_until=args.observed_until, target_source=target)
    if not args.toy:
        result["input_sha256"] = {"data": file_sha(args.data), "labels": file_sha(args.labels),
                                  "contacts": file_sha(args.contacts) if args.contacts else None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
