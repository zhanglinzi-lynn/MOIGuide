"""Reproduce the blinded development audit and its multilingual sentiment comparator."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

PLATFORMS = ("weibo", "twitter", "rednote")
SEED = "MOIGuide-dev-audit-20261205-v1"
MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
REVISION = "82107f4ccba672c9ab1eee538e727e462cad21de"
TOPIC = re.compile(
    r"公平|公正|不公|操控|贿赂|利益冲突|双盲|偏见|刷分|改分|威胁|施压|打分|评分|"
    r"fair|bias|brib|collu[sd]|coerc|undermin|intimidat|manipulat|double[- ]blind|"
    r"integrity|threat|score", re.I)
QUOTAS = {"retained": 6, "ambiguous": 2, "no_lexical_content": 2,
          "low_topic": 8, "low_other": 6}
SAMPLE_SIZE = 22


def rank(platform, event_id):
    return hashlib.sha256(f"{SEED}/{platform}/{event_id}".encode()).digest()


def draw(raw_dir, old_dir):
    """Return strata and current text separated, with only strictly earlier parent context."""
    selected = []
    for platform in PLATFORMS:
        events = json.loads((raw_dir / f"{platform}.json").read_text())["events"]
        by_id = {e["id"]: e for e in events}
        with (old_dir / f"{platform}.audit.csv").open() as stream:
            audit = {r["event_id"]: r for r in csv.DictReader(stream)}
        times = sorted(e["time"] for e in events if e["has_text"])
        cutoff = times[math.ceil(.6 * len(times)) - 1]
        strata = defaultdict(list)
        for e in events:
            if not e["has_text"] or e["time"] >= cutoff:
                continue
            status = audit[e["id"]]["status"]
            group = status
            if status == "low_entailment":
                group = "low_topic" if TOPIC.search(e["text"]) else "low_other"
            strata[group].append(e["id"])
        for values in strata.values():
            values.sort(key=lambda key: rank(platform, key))
        take = set()
        for group, n in QUOTAS.items():
            take.update(strata[group][:min(n, SAMPLE_SIZE - len(take))])
        rest = sorted((k for values in strata.values() for k in values if k not in take),
                      key=lambda k: rank(platform, k))
        take.update(rest[:max(0, SAMPLE_SIZE - len(take))])
        for group, keys in strata.items():
            for k in keys:
                if k not in take:
                    continue
                e = by_id[k]
                par = by_id.get(e.get("parent"))
                parent = par.get("text", "") if par and par["time"] < e["time"] else ""
                selected.append(dict(platform=platform, event_id=k, stratum=group,
                                     legacy_stance=audit[k]["stance"], text=e["text"], parent=parent))
    return sorted(selected, key=lambda r: (r["platform"], r["event_id"]))


def predict_sentiment(records, model_dir=None):
    """Run XLM-T on the current post, masking links and mentions."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = model_dir or MODEL
    kwargs = {"local_files_only": True} if model_dir else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs).eval()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    output = {}
    for index in range(0, len(records), 4):
        batch = records[index:index + 4]
        texts = [re.sub(r"https?://\S+", "http", re.sub(r"@[\w.-]+", "@user", r["text"]))
                 for r in batch]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.inference_mode():
            scores = model(**enc.to(device)).logits.softmax(dim=-1).cpu().tolist()
        for record, row in zip(batch, scores):
            label = model.config.id2label[max(range(len(row)), key=row.__getitem__)].lower()
            if label not in {"negative", "neutral", "positive"}:
                raise ValueError(f"Unknown sentiment label: {label}")
            output[record["platform"], record["event_id"]] = label
    return output


def read_predictions(directory, sample_keys):
    result = {}
    for platform in PLATFORMS:
        with (directory / f"{platform}.audit.csv").open() as stream:
            for row in csv.DictReader(stream):
                key = platform, row["event_id"]
                if key not in sample_keys:
                    continue
                if key in result or row["stance"] not in {"", "-1", "0", "1"}:
                    raise ValueError(f"Invalid or duplicated prediction for {key}")
                result[key] = row
    if result.keys() != sample_keys:
        raise ValueError(f"Missing predictions for {sample_keys - result.keys()}")
    return result


def write_parent_ablation(records, raw_dir, out):
    """Keep audited authors' post texts and IDs, removing only their direct-parent inputs."""
    keys = {(r["platform"], r["event_id"]) for r in records}
    out.mkdir(parents=True, exist_ok=True)
    for platform in PLATFORMS:
        raw = json.loads((raw_dir / f"{platform}.json").read_text())
        events = [dict(e, parent=None) for e in raw["events"] if (platform, e["id"]) in keys]
        (out / f"{platform}.json").write_text(
            json.dumps({"platform": platform, "events": events}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_dir", type=Path)
    p.add_argument("old_dir", type=Path, help="Original auto_stance.py .audit.csv directory")
    p.add_argument("out", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--parent-ablation-inputs", action="store_true",
                       help="Write private sampled data with empty parent context for context_stance.py")
    modes.add_argument("--blind", action="store_true", help="Write private source text for review")
    modes.add_argument("--review", type=Path, help="Join frozen audit labels and run XLM-T")
    p.add_argument("--context-audit-directory", type=Path, help="Full contextual classifier .audit.csv files")
    p.add_argument("--clipped-audit-directory", type=Path, help="Optional 224-token context audit outputs")
    p.add_argument("--without-parent-audit-directory", type=Path, help="Matched no-parent audit outputs")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--second-review", type=Path, help="Optional independent audit subset CSV")
    args = p.parse_args()
    records = draw(args.raw_dir, args.old_dir)
    if args.parent_ablation_inputs:
        write_parent_ablation(records, args.raw_dir, args.out)
        return
    if args.blind:
        args.out.write_text(json.dumps(
            [{k: r[k] for k in ("platform", "event_id", "text", "parent")} for r in records],
            ensure_ascii=False, indent=2))
        return
    with args.review.open() as stream:
        ratings = {(r["platform"], r["event_id"]): r for r in csv.DictReader(stream)}
    if set(ratings) != {(r["platform"], r["event_id"]) for r in records}:
        raise ValueError("The reviewed event IDs differ from the fixed sample.")
    second = {k: v["second_reader"] for k, v in ratings.items() if v.get("second_reader")}
    if args.second_review:
        with args.second_review.open() as stream:
            second = {(r["platform"], r["event_id"]): r["second_reader"] for r in csv.DictReader(stream)}
    if not set(second) <= set(ratings) or not set(second.values()) <= {"1", "0", "-1", "abstain"}:
        raise ValueError("Invalid second review sample or labels.")
    candidates = {}
    if args.context_audit_directory:
        candidates["context"] = read_predictions(args.context_audit_directory, ratings.keys())
    if args.clipped_audit_directory:
        candidates["clipped"] = read_predictions(args.clipped_audit_directory, ratings.keys())
    if args.without_parent_audit_directory:
        candidates["without_parent"] = read_predictions(args.without_parent_audit_directory, ratings.keys())
    sentiment = predict_sentiment(records, args.model_dir)
    fields = ["platform", "event_id", "stratum", "review_stance", "review_reason",
              "legacy_stance", "xlmt_sentiment", "second_reader"]
    for name in candidates:
        fields.append(f"{name}_stance")
        if name == "context":
            fields.append("parent_event")
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for r in records:
            key = (r["platform"], r["event_id"])
            extra = {f"{name}_stance": rows[key]["stance"] for name, rows in candidates.items()}
            if "context" in candidates:
                extra["parent_event"] = candidates["context"][key]["parent_event"]
            writer.writerow(dict(platform=key[0], event_id=key[1], stratum=r["stratum"],
                                 review_stance=ratings[key]["review_stance"],
                                 review_reason=ratings[key]["review_reason"],
                                 legacy_stance=r["legacy_stance"], xlmt_sentiment=sentiment[key],
                                 second_reader=second.get(key, ""), **extra))


if __name__ == "__main__":
    main()
