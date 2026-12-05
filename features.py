"""Build the three incidence views using information observable strictly before a cutoff."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from evaluation import observed_references


@dataclass
class Snapshot:
    user_ids: tuple[str, ...]
    thread_ids: tuple[str, ...]
    text_ids: tuple[str, ...]
    user_features: Tensor
    text_features: Tensor
    group_features: Tensor
    author_text: Tensor
    user_memberships: Tensor
    text_memberships: Tensor
    text_adjacency: Tensor
    group_adjacency: Tensor
    relative_overlap: Tensor
    diagnostics: dict[str, Any]

    @property
    def has_readout(self) -> bool:
        return bool(self.text_ids)

    @property
    def embedding_dim(self) -> int:
        return self.text_features.shape[1] - 2


class LocalBertEncoder:
    """Masked mean of locally stored BERT hidden states. No model download or fine-tuning."""

    def __init__(self, path: str | Path, batch_size: int = 16, max_length: int = 128):
        from transformers import AutoModel, AutoTokenizer

        path = Path(path)
        if not path.is_dir():
            raise ValueError("A local pretrained BERT model directory is required.")
        if batch_size < 1 or max_length < 1:
            raise ValueError("batch_size and max_length must be positive.")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        if self.model.config.model_type != "bert":
            raise ValueError("LocalBertEncoder requires a BERT checkpoint.")
        self.dimension = self.model.config.hidden_size
        self.batch_size = batch_size
        self.max_length = max_length

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> Tensor:
        batches = []
        for start in range(0, len(texts), self.batch_size):
            tokens = self.tokenizer(
                texts[start:start + self.batch_size], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            batches.append((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
        return torch.cat(batches) if batches else torch.empty(0, self.dimension)


def _coo(rows, shape, values=None) -> Tensor:
    pairs = list(rows)
    indices = (torch.tensor(pairs, dtype=torch.long).T.contiguous()
               if pairs else torch.empty((2, 0), dtype=torch.long))
    weights = (torch.ones(len(pairs), dtype=torch.float32) if values is None
               else torch.tensor(list(values), dtype=torch.float32))
    return torch.sparse_coo_tensor(indices, weights, shape, check_invariants=True).coalesce()


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def _profiles_before(records, cutoff):
    """Never backfill a user profile that lacks an explicit observation timestamp."""
    latest = {}
    for record in records:
        uid = str(record["id"])
        for profile in [record, *record.get("snapshots", [])]:
            stamp = _number(profile.get("as_of"))
            if stamp is not None and stamp < cutoff and (uid not in latest or stamp >= latest[uid][0]):
                latest[uid] = stamp, profile
    return {uid: profile for uid, (_, profile) in latest.items()}


def _user_features(ids, membership, profiles, observed_rates):
    out = torch.zeros(len(ids), 3)
    known_disclosure = []
    coverage = Counter(disclosure=0, historical_activity=0, prefix_activity_proxy=0, influence=0)
    for i, uid in enumerate(ids):
        p = profiles.get(uid, {})
        fields = ("avatar", "verified", "description", "education")
        if any(f in p for f in fields):
            out[i, 0] = sum(bool(p.get(f)) for f in fields) / len(fields)
            known_disclosure.append(i)
            coverage["disclosure"] += 1
        posts, start = _number(p.get("post_count")), _number(p.get("registered_at"))
        observed_at = _number(p.get("as_of"))
        if posts is not None and posts >= 0 and start is not None and observed_at is not None and start < observed_at:
            # The numerator and denominator refer to the same profile observation.
            out[i, 1] = posts / ((observed_at - start) / 24)
            coverage["historical_activity"] += 1
        elif observed_rates is not None:
            out[i, 1] = observed_rates.get(uid, 0)
            coverage["prefix_activity_proxy"] += 1
        followers, following = _number(p.get("followers")), _number(p.get("following"))
        if followers is not None and followers >= 0 and following is not None and following > 0:
            out[i, 2] = (followers / following) * len(membership[i])
            coverage["influence"] += 1
    if known_disclosure:
        col = out[known_disclosure, 0]
        span = col.max() - col.min()
        out[known_disclosure, 0] = (col - col.min()) / span if span > 0 else 0
    if ids and out[:, 2].max() > 0:
        out[:, 2] /= out[:, 2].max()
    return out, dict(coverage)


def _entropy_weights(counts):
    """Entropy-weight method across available texts; all-zero channels carry no weight."""
    totals = counts.sum(0)
    available = totals > 0
    if not available.any():
        return torch.zeros(3)
    weights = torch.zeros(3)
    if counts.shape[0] > 1:
        p = counts[:, available] / totals[available]
        entropy = -(p * p.clamp_min(1e-30).log()).sum(0) / math.log(counts.shape[0])
        weights[available] = (1 - entropy).clamp_min(0)
    if weights.sum() < 1e-6:
        weights = available.float()
    return weights / weights.sum()


def _semantics(texts, dim, encoder):
    out = torch.zeros(len(texts), dim)
    missing, raw_rows, raw_text = 0, [], []
    for j, e in enumerate(texts):
        if e.get("embedding") is not None:
            row = torch.as_tensor(e["embedding"], dtype=torch.float32)
            if row.shape != (dim,) or not torch.isfinite(row).all():
                raise ValueError(f"Event {e['id']} needs a finite {dim}-element embedding.")
            out[j] = row
        elif encoder is not None and str(e.get("text") or "").strip():
            raw_rows.append(j)
            raw_text.append(e["text"])
        else:
            missing += 1
    if raw_rows:
        encoded = torch.as_tensor(encoder(raw_text), dtype=torch.float32)
        if encoded.shape != (len(raw_rows), dim) or not torch.isfinite(encoded).all():
            raise ValueError("The encoder returned an invalid shape or nonfinite features.")
        out[raw_rows] = encoded
    return out, {"precomputed": len(texts) - missing - len(raw_rows),
                 "encoded_local": len(raw_rows), "missing_zero": missing}


def _interaction_counts(events, texts, cutoff):
    observed = defaultdict(lambda: [0, 0, 0])
    for _, kind, parent in observed_references(events):
        key = str(parent["id"])
        if kind in ("comment", "reply"):
            observed[key][0] += 1
        elif kind in ("repost", "quote"):
            observed[key][1] += 1
    counts = torch.zeros(len(texts), 3)
    measured = Counter()
    for j, e in enumerate(texts):
        values = observed[str(e["id"])].copy()
        stamp = _number(e.get("counts_as_of"))
        # Only counters measured by the cutoff are usable. Captured responses provide
        # a lower bound when no timely counter is available; likes have no such proxy.
        if stamp is not None and float(e["time"]) <= stamp < cutoff:
            for k, name in enumerate(("comments", "reposts", "likes")):
                value = _number(e.get(name))
                if value is not None and value >= 0:
                    values[k] = max(values[k], value)
                    measured[name] += 1
        counts[j] = torch.tensor(values)
    return counts, dict(measured)


def build_snapshot(data: dict, cutoff: float, *, embedding_dim: int = 32, encoder=None,
                   decay: float = 0.5, scale_hours: float = 24.0,
                   activity_fallback: str = "observed_rate") -> Snapshot:
    """Build user, text and discussion features using observations before the cutoff.

    Timestamps, including profile as_of values, are expressed in hours.

    Events require id/user/thread/time/kind/has_text. Additional thread membership, if
    observed at the event time, can be supplied as a list in event['threads'].
    A plain repost contributes user membership and feedback, but adds no text node.
    With no timely registration/profile record, observed_rate substitutes expressive
    events per observed day for lifetime posting frequency (minimum one day exposure).
    Set activity_fallback="zero" to disable that proxy. Diagnostics identify coverage.
    """
    if not math.isfinite(cutoff) or not 0 < decay < 1 or not math.isfinite(scale_hours) or scale_hours <= 0:
        raise ValueError("Use a finite cutoff, 0 < decay < 1 and a finite positive time scale.")
    if embedding_dim < 1:
        raise ValueError("embedding_dim must be positive.")
    if activity_fallback not in ("observed_rate", "zero"):
        raise ValueError("activity_fallback must be 'observed_rate' or 'zero'.")
    events = [e for e in data["events"] if float(e["time"]) < cutoff]
    events.sort(key=lambda e: (float(e["time"]), str(e["id"])))
    if len({str(e["id"]) for e in events}) != len(events):
        raise ValueError("Each visible event must have a unique id.")
    texts = [e for e in events if e["has_text"]]
    users = tuple(sorted({str(e["user"]) for e in events}))
    authors = {uid: i for i, uid in enumerate(users)}
    affiliations = {str(e["id"]): {str(e["thread"]), *map(str, e.get("threads", []))} for e in events}
    groups = tuple(sorted({key for keys in affiliations.values() for key in keys}))
    group_index = {key: i for i, key in enumerate(groups)}
    n, m, k = len(users), len(texts), len(groups)
    user_groups = [set() for _ in users]
    group_users = [set() for _ in groups]
    group_texts = [set() for _ in groups]
    for e in events:
        i = authors[str(e["user"])]
        for key in affiliations[str(e["id"])]:
            h = group_index[key]
            user_groups[i].add(h)
            group_users[h].add(i)
    author_rows, text_rows, relation_rows = [], [], []
    for j, e in enumerate(texts):
        i = authors[str(e["user"])]
        author_rows.append((i, j))
        for h in sorted(user_groups[i]):
            relation_rows.extend(((h, k + j), (k + j, h)))
        for key in affiliations[str(e["id"])]:
            h = group_index[key]
            text_rows.append((j, h))
            group_texts[h].add(j)
    common_users = Counter(pair for hs in user_groups for pair in combinations(sorted(hs), 2))
    neighbors = Counter()
    group_pairs, overlap_weights, common_weights = [], [], []
    for (a, b), count in sorted(common_users.items()):
        n_text = len(group_texts[a] & group_texts[b])
        union = len(group_users[a]) + len(group_users[b]) - count + len(group_texts[a]) + len(group_texts[b]) - n_text
        group_pairs.extend(((a, b), (b, a)))
        common_weights.extend((count, count))
        overlap_weights.extend(((count + n_text) / union,) * 2)
        neighbors[a] += 1
        neighbors[b] += 1
    profiles = _profiles_before(data.get("users", []), cutoff)
    observed_rates = None
    if activity_fallback == "observed_rate" and events:
        observed_days = max(1.0, (cutoff - float(events[0]["time"])) / 24)
        counts_by_author = Counter(str(e["user"]) for e in texts)
        observed_rates = {uid: count / observed_days for uid, count in counts_by_author.items()}
    u, coverage = _user_features(users, user_groups, profiles, observed_rates)
    g = torch.zeros(k, 5)
    for h, members in enumerate(group_users):
        g[h, 0] = len(members)
        g[h, 1:4] = u[sorted(members)].mean(0)
        g[h, 4] = neighbors[h]
    sem, sem_info = _semantics(texts, embedding_dim, encoder)
    counts, measured = _interaction_counts(events, texts, cutoff)
    weights = _entropy_weights(counts)
    age = torch.tensor([decay ** ((cutoff - float(e["time"])) / scale_hours) for e in texts])
    p = torch.cat((age[:, None], (counts @ weights)[:, None], sem), dim=1)
    diagnostics = {
        "cutoff": cutoff, "events": len(events), "expressive_events": m,
        "profiles_observed": sum(uid in profiles for uid in users), "profile_coverage": coverage,
        "activity_fallback": activity_fallback,
        "timely_counters": measured, "impact_entropy_weights": weights.tolist(),
        "impact_fallback": "prefix replies/reposts; unavailable likes contribute zero",
        "semantic_sources": sem_info, "embedding_source": data.get("embedding_source", "unspecified"),
        "readout_threads": sum(bool(group) for group in group_texts),
        "zero_text_reason": None if m else ("no visible events" if not events else "no expressive events"),
    }
    return Snapshot(
        users, groups, tuple(str(e["id"]) for e in texts), u, p, g,
        _coo(author_rows, (n, m)),
        _coo(((i, h) for i, hs in enumerate(user_groups) for h in sorted(hs)), (n, k)),
        _coo(text_rows, (m, k)), _coo(relation_rows, (k + m, k + m)),
        _coo(group_pairs, (k, k), common_weights), _coo(group_pairs, (k, k), overlap_weights),
        diagnostics,
    )
