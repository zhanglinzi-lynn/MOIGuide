"""Train a one-step consensus forecaster on chronologically separated windows."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from evaluation import forecast_errors, load_dataset, load_labels, visible_edges, window_targets
from features import LocalBertEncoder, build_snapshot
from models import MOIGuide
from simulation import initialize_neural_state, neural_step, observed_adjacency


def series_time_reference(data, end):
    """Identify comparable hour axes without storing source text or paths in the checkpoint."""
    if data.get("series_id") is not None and data.get("time_origin") is not None:
        method = "declared_series_and_origin"
        values = [data["platform"], data["series_id"], data["time_origin"]]
    else:
        # Datasets can have local IDs and an implicit time origin. Match the
        # actual event history through selection; later appends do not change its identity.
        method = "event_history_to_validation_end"
        ordered = sorted((e for e in data["events"] if e["time"] < end),
                         key=lambda e: (e["time"], e["id"]))
        values = [[e["id"], float(e["time"]), e["user"], e["thread"], e["kind"], e.get("parent"),
                   e.get("text"), e.get("embedding")] for e in ordered]
    digest = hashlib.sha256(json.dumps(values, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    return {"method": method, "sha256": digest}


def bert_identity(encoder):
    """Identify the effective weights, tokenization and pooling independently of directory name."""
    tokenizer = encoder.tokenizer
    config = encoder.model.config.to_dict()
    for field in ("_name_or_path", "transformers_version"):
        config.pop(field, None)
    if getattr(tokenizer, "is_fast", False):
        tokenizer_state = json.loads(tokenizer.backend_tokenizer.to_str())
    else:
        # Slow BERT tokenizers expose their vocabulary and normalization rules via this same local export.
        tokenizer_state = {}
        with TemporaryDirectory() as folder:
            tokenizer.save_pretrained(folder)
            for path in sorted(Path(folder).iterdir()):
                if path.suffix == ".json":
                    content = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(content, dict):
                        content.pop("name_or_path", None)
                    tokenizer_state[path.name] = content
                else:
                    tokenizer_state[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    preprocessing = {
        "config": config, "pool": "masked_mean_v1", "max_length": encoder.max_length,
        "tokenizer": tokenizer_state,
        "padding_side": tokenizer.padding_side, "truncation_side": tokenizer.truncation_side,
        "special_tokens": tokenizer.special_tokens_map,
    }
    digest = hashlib.sha256(json.dumps(preprocessing, sort_keys=True).encode())
    for name, value in sorted(encoder.model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return "sha256:" + digest.hexdigest()


def text_inputs(data, bert_dir):
    """Choose a single feature space for all expressive events and record its provenance."""
    source = data.get("embedding_source")
    expressed = [e for e in data["events"] if e["has_text"]]
    raw_only = any(e.get("text") and e.get("embedding") is None for e in expressed)
    if bert_dir is None:
        if source == "local_text" or raw_only:
            raise ValueError("Raw text input requires --bert-dir pointing to a local BERT model and tokenizer.")
        return int(data.get("embedding_dim", 32)), source, None, None
    if source not in (None, "local_text") or any(e.get("embedding") is not None for e in expressed):
        raise ValueError("--bert-dir requires raw text, not precomputed or toy embeddings. "
                         "Provide the original text in each expressive event and omit its embedding.")
    if any(not isinstance(e.get("text"), str) or not e["text"].strip() for e in expressed):
        raise ValueError("--bert-dir requires nonempty text for each event with has_text=true.")
    if not Path(bert_dir).is_dir():
        raise ValueError("--bert-dir must be an existing local directory with BERT model and tokenizer files.")
    try:
        encoder = LocalBertEncoder(bert_dir)
    except ImportError as exc:
        raise ValueError("Local BERT encoding requires the optional transformers package and its tokenizer.") from exc
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not load the local BERT model and tokenizer: {exc}") from exc
    fingerprint = bert_identity(encoder)
    cache = {}

    def encode(texts):
        # Earlier events recur in successive prefixes. Encode each distinct text once.
        missing = list(dict.fromkeys(text for text in texts if text not in cache))
        if missing:
            cache.update(zip(missing, encoder(missing)))
        return torch.stack([cache[text] for text in texts])

    return encoder.dimension, "local_bert", fingerprint, encode


class Forecaster(nn.Module):
    """Encode the observed prefix, propagate one round with the known texts, then read out."""
    def __init__(self, embedding_dim, hidden_dim=24, layers=2, user_only=False):
        super().__init__()
        self.encoder = MOIGuide(embedding_dim=embedding_dim, hidden_dim=hidden_dim, layers=layers, user_only=user_only)
        # With fixed text incidences the user-only transition is outside the loss path.
        self.register_buffer("user_transition", torch.eye(hidden_dim))
        self.text_transition = nn.Parameter(torch.eye(hidden_dim))
        self.group_transition = nn.Parameter(torch.eye(hidden_dim))

    @property
    def transitions(self):
        return self.user_transition, self.text_transition, self.group_transition

    def forward(self, snapshot, adjacency):
        state = initialize_neural_state(self.encoder, snapshot)
        _, predicted = neural_step(self.encoder, state, adjacency, self.transitions)
        return predicted.reshape(())


def synthetic_series():
    """Artificial, labelled unit-scale fixture for exercising training and evaluation."""
    users = [{"id": f"u{i}"} for i in range(8)]
    threads = [{"id": f"g{i}"} for i in range(3)]
    events, labels = [], {}
    for day in range(24):
        for j in range(6):
            group = j % 3
            stance = (-1, 0, 1)[(day // 3 + group) % 3]
            event_id = f"s{day:02d}_{j}"
            features = [float(i == stance + 1) for i in range(8)]
            events.append({"id": event_id, "user": users[(day + j) % 8]["id"],
                           "thread": threads[group]["id"], "kind": "post" if j < 3 else "reply",
                           "time": day * 24 + 2 * j, "has_text": True, "embedding": features,
                           "parent": None if j < 3 else f"s{day:02d}_{j-3}"})
            labels[event_id] = stance if group != 2 else (-1, 0, 1)[day % 3]
    return {"schema_version": 1, "platform": "synthetic_training_fixture", "embedding_dim": 8,
            "embedding_source": "synthetic_features", "users": users,
            "threads": threads, "events": events}, labels


def run(args):
    if args.toy:
        if args.labels:
            raise ValueError("--toy supplies its own artificial labels.")
        data, labels = synthetic_series()
    else:
        if not args.labels:
            raise ValueError("Supply --labels with event_id,stance values for the training data.")
        data = load_dataset(args.data)
        labels = load_labels(args.labels, data["events"])
    if args.epochs < 1 or args.hidden < 1 or args.layers < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("epochs, hidden, layers and learning rate must be positive.")
    torch.manual_seed(args.seed)
    dim, feature_source, encoder_id, encode = text_inputs(data, getattr(args, "bert_dir", None))
    targets = window_targets(data["events"], labels, args.hours)
    examples = []
    for start, target in targets.items():
        snap = build_snapshot(data, start, embedding_dim=dim, encoder=encode)
        if snap.has_readout:
            edges = visible_edges(data["events"], start)
            A = observed_adjacency(snap.user_ids, edges)
            examples.append((start, snap, torch.as_tensor(A, dtype=torch.float32), target))
    if len(examples) < 5:
        raise ValueError("Need at least five labelled target windows with an expressive history. "
                         "Supply more labelled data or choose a suitable --hours value.")
    n_train = int(0.6 * len(examples))
    n_valid = max(1, int(0.2 * len(examples)))
    train = examples[:n_train]
    valid = examples[n_train:n_train+n_valid]
    test = examples[n_train+n_valid:]
    model = Forecaster(dim, args.hidden, args.layers, args.user_only)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_score, best_state = math.inf, None
    for _ in range(args.epochs):
        model.train()
        for _, snap, adjacency, target in train:
            optimizer.zero_grad()
            loss = (model(snap, adjacency) - target).abs()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = sum(abs(model(s, a).item() - y) for _, s, a, y in valid) / len(valid)
        if score < best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())
    if best_state is None:
        raise FloatingPointError("Validation did not produce a finite loss.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predictions = [model(s, a).item() for _, s, a, _ in test]
    truth = [e[3] for e in test]
    provenance = "synthetic_fixture" if args.toy else "user_supplied_annotations"
    last_validation_window_end = valid[-1][0] + args.hours
    report = {"platform": data["platform"], "target_source": provenance,
              "last_validation_window_end": last_validation_window_end,
              "embedding_source": feature_source, "embedding_dim": dim, "encoder_id": encoder_id,
              "seed": args.seed, "window_hours": args.hours, "user_only": args.user_only,
              "split_windows": {"train": len(train), "validation": len(valid), "test": len(test)},
              "validation_MAE": best_score, "test": forecast_errors(truth, predictions),
              "test_predictions": [{"target_start": e[0], "observed": e[3], "predicted": p}
                                   for e, p in zip(test, predictions)]}
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format_version": 1, "embedding_dim": dim, "hidden_dim": args.hidden,
                    "layers": args.layers, "user_only": args.user_only, "platform": data["platform"],
                    "embedding_source": feature_source, "encoder_id": encoder_id, "target_source": provenance,
                    "last_validation_window_end": last_validation_window_end,
                    "time_reference": series_time_reference(data, last_validation_window_end),
                    "model": best_state}, args.save)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="MOIGuide dataset JSON")
    source.add_argument("--toy", action="store_true", help="Run an explicitly synthetic labelled example")
    parser.add_argument("--labels", type=Path, help="CSV with event_id,stance columns")
    parser.add_argument("--bert-dir", type=Path, help="Local BERT model/tokenizer directory for private text input")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--user-only", action="store_true", help="Use only the user view for the encoder ablation")
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(run(arguments), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
