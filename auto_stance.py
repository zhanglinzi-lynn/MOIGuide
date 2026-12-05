"""Create automatic stance labels and independent masked-mean multilingual BERT features.

Inputs are private, platform-local JSON files from prepare_data.py --local-text.
A frozen multilingual NLI model scores issue-specific hypotheses. The forecasting
encoder is a different frozen model and receives the post alone. Reviewer names,
account names and raw post text are omitted from all outputs.

Examples: python auto_stance.py labels --data private/raw --out private/labels
          python auto_stance.py encode --data private/raw --out private/encoded
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from evaluation import load_dataset


MODELS = {
    "labels": ("MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
               "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e"),
    "encode": ("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
               "876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc"),
}
TOKENIZER_FILES = {
    "labels": (("added_tokens.json", "config.json", "special_tokens_map.json", "spm.model",
                "tokenizer.json", "tokenizer_config.json"),
               "0a2c67698ca6ba3b46b85ca086883d45f315f37b0e4399cabf8b2ec574ee3b36"),
    "encode": (("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt"),
               "926effb4c9102fc1992a810423da3a80b63c82467792cbdecd091528147fe486"),
}
PROPOSITION = {"zh": "此次身份泄露损害了本轮评审的公正性。",
               "en": "This identity leak harmed the fairness of this review round."}
HYPOTHESES = {
    "zh": ["此次身份泄露损害了本轮评审的公正性。",
           "此次身份泄露没有损害本轮评审的公正性。",
           "对于此次身份泄露是否损害本轮评审的公正性，发言者明确表示尚无定论。"],
    "en": ["This identity leak harmed the fairness of this review round.",
           "This identity leak did not harm the fairness of this review round.",
           "The writer explicitly reserves judgment on whether this identity leak harmed the fairness of this review round."],
}
STANCES = [1, -1, 0]
MIN_SCORE = 0.40
MIN_MARGIN = 0.08
CJK = re.compile(r"[\u3400-\u9fff]")


def post_language(text):
    """Chinese hypotheses for Chinese text, English hypotheses for other text."""
    # Chinese posts often include Latin technical terms; a single isolated Han
    # character in primarily English prose does not switch the hypothesis language.
    n_han = len(CJK.findall(text))
    n_latin = len(re.findall(r"[A-Za-z]", text))
    return "zh" if n_han and n_han * 4 >= n_latin else "en"


def load_encoder(mode, local_dir, device):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    repo, rev, expected = MODELS[mode]
    if local_dir is None:
        from huggingface_hub import snapshot_download
        local_dir = Path(snapshot_download(repo_id=repo, revision=rev,
                              allow_patterns=["*.json", "model.safetensors", "vocab.txt", "spm.model"]))
    digest = hashlib.sha256()
    with (Path(local_dir) / "model.safetensors").open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            digest.update(chunk)
    files, token_digest = TOKENIZER_FILES[mode]
    tokenizer_hash = hashlib.sha256()
    for name in files:
        contents = (Path(local_dir) / name).read_bytes()
        tokenizer_hash.update(name.encode() + bytes([0]) + hashlib.sha256(contents).digest())
    if digest.hexdigest() != expected or tokenizer_hash.hexdigest() != token_digest:
        raise ValueError(f"Model, tokenizer or configuration do not match {repo} at {rev}")
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    cls = AutoModelForSequenceClassification if mode == "labels" else AutoModel
    net = cls.from_pretrained(local_dir, local_files_only=True).to(device).eval()
    return net, tok


def predict_batch(mode, net, tokenizer, device, texts):
    if mode == "labels":
        pairs = [(s, h) for s in texts for h in HYPOTHESES[post_language(s)]]
        premises, hypotheses = zip(*pairs)
        inputs = tokenizer(list(premises), list(hypotheses), max_length=192,
                           padding=True, truncation="only_first", return_tensors="pt")
        logits = net(**inputs.to(device)).logits.float()
        column = {key.lower(): value for key, value in net.config.label2id.items()}["entailment"]
        return logits.softmax(dim=-1)[:, column].reshape(-1, 3).cpu().numpy()
    inputs = tokenizer(texts, max_length=128, padding=True, truncation=True, return_tensors="pt").to(device)
    hidden = net(**inputs).last_hidden_state.float()
    mask = inputs["attention_mask"].unsqueeze(-1)
    return ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()


def eligible(text):
    return any(c.isalpha() for c in text)


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def save_csv(path, header, rows):
    def write(stream):
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    atomic_write(path, write)


def save_json(path, data):
    atomic_write(path, lambda f: json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def write_labels(out, data, inference):
    platform = data["platform"]
    audit, labels = [], []
    reasons, stance_counts = Counter(), Counter()
    for event in data["events"]:
        text = event.get("text", "")
        stance, p, margin = "", ["", "", ""], ""
        if not event["has_text"]:
            status = "no_new_text"
        elif not eligible(text):
            status = "no_lexical_content"
        else:
            p = inference[text]
            best, runnerup = np.argsort(-p, kind="stable")[:2]
            gap = float(p[best] - p[runnerup])
            if p[best] < MIN_SCORE:
                status = "low_entailment"
            elif gap < MIN_MARGIN:
                status = "ambiguous"
            else:
                status = "retained"
                stance = STANCES[best]
                labels.append((event["id"], stance))
                stance_counts[stance] += 1
            margin = f"{gap:.7f}"
            p = [f"{v:.7f}" for v in p]
        reasons[status] += 1
        audit.append([event["id"], stance, status, *p, margin, post_language(text) if text else ""])
    save_csv(out / f"{platform}.csv", ["event_id", "stance"], labels)
    save_csv(out / f"{platform}.audit.csv", ["event_id", "stance", "status", "p_support", "p_oppose",
                                            "p_explicit_neutral", "margin", "hypothesis_language"], audit)
    result = dict(platform=platform, source="automatic_nli", model=MODELS["labels"][0],
                  revision=MODELS["labels"][1], proposition=PROPOSITION, hypotheses=HYPOTHESES,
                  threshold=MIN_SCORE, margin=MIN_MARGIN, max_tokens=192,
                  status_counts=dict(reasons), stance_counts=dict(stance_counts))
    save_json(out / f"{platform}.labels.json", result)
    print(platform, "automatic label counts", json.dumps(dict(stance_counts)), dict(reasons), flush=True)


def write_encoded(out, data, inference, dim):
    result = {field: data[field] for field in ["schema_version", "platform", "users", "threads"]}
    # The converter already strips identifiers. Whitelisting event fields keeps
    # raw text and any user-added private metadata out of the derived file.
    result["users"] = [{"id": u["id"]} for u in result["users"]]
    result["threads"] = [{"id": g["id"]} for g in result["threads"]]
    result.update(embedding_source=f"{MODELS['encode'][0]}@{MODELS['encode'][1]}:masked_mean:128",
                  embedding_dim=int(dim), events=[])
    for event in data["events"]:
        record = {key: event[key] for key in ("id", "user", "thread", "time", "kind", "parent", "has_text",
                                               "references", "mentions", "threads") if key in event}
        if record["has_text"]:
            record["embedding"] = [round(float(v), 7) for v in inference[event["text"]]]
        result["events"].append(record)
    save_json(out / f"{data['platform']}.json", result)
    print(data["platform"], "encoded", sum(e["has_text"] for e in data["events"]), "expressions", flush=True)


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.data.resolve() == args.out.resolve():
        raise ValueError("Select a separate output directory to preserve raw records")
    net, tok = load_encoder(args.mode, args.model_dir, args.device)
    for platform in args.platform or ("weibo", "rednote", "twitter"):
        data = load_dataset(args.data / f"{platform}.json")
        if data["platform"] != platform or data.get("embedding_source") != "local_text":
            raise ValueError("Expected a private --local-text platform export")
        if any(not e.get("text", "").strip() for e in data["events"] if e["has_text"]):
            raise ValueError("Missing text for an expressive event")
        unique = {e["text"] for e in data["events"] if e["has_text"]}
        if args.mode == "labels":
            unique = {text for text in unique if eligible(text)}
        ordered = sorted(unique, key=lambda text: (len(text), text))
        inference = {}
        for i in range(0, len(ordered), args.batch_size):
            batch = ordered[i:i+args.batch_size]
            values = predict_batch(args.mode, net, tok, args.device, batch)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite model outputs")
            inference.update(zip(batch, values))
            if i % (args.batch_size * 10) == 0 or i + len(batch) == len(ordered):
                print(args.mode, platform, i + len(batch), "/", len(ordered), flush=True)
        if args.mode == "labels":
            write_labels(args.out, data, inference)
        else:
            write_encoded(args.out, data, inference, net.config.hidden_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("labels", "encode"))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, help="Local pinned snapshot; otherwise fetch the specified revision")
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--platform", action="append", choices=("twitter", "weibo", "rednote"))
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args()
    if args.batch_size <= 0:
        ap.error("Batch size must be positive")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    run(args)
