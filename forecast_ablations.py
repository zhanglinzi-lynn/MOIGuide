"""MOIGuide and its four ablations on the same one-window-ahead task.

The observed text nodes and their incidences are fixed during the forecast step.
Algorithm 4 sends the updated user adjacency only to the user stream. Thus the
human/bot increments can change individual opinions and user links while the
printed text/group consensus readout and its trainable gradients stay identical.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from evaluation import visible_edges, window_targets
from features import Snapshot, _coo, build_snapshot
from simulation import SimulationConfig, _activity, initialize_neural_state, neural_step
from train import Forecaster


@dataclass
class Origin:
    start: float
    snapshot: Snapshot
    adjacency: torch.Tensor


def _origin(data, start, dim, encode):
    snapshot = build_snapshot(data, start, embedding_dim=dim, encoder=encode)
    if not snapshot.has_readout:
        raise ValueError(f"No text observed before forecast origin {start}")
    index = {uid: i for i, uid in enumerate(snapshot.user_ids)}
    pairs = []
    for a, b in visible_edges(data["events"], start):
        if a != b and a in index and b in index:
            pairs.extend(((index[a], index[b]), (index[b], index[a])))
    return Origin(float(start), snapshot, _coo(pairs, (len(index), len(index))))


def _fit(train, valid, targets, dim, user_only, lrs, epochs, seed):
    best_loss = math.inf
    best_state = None
    for lr in lrs:
        torch.manual_seed(seed)
        model = Forecaster(dim, user_only=user_only)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epochs):
            model.train()
            for item in train:
                optimizer.zero_grad()
                prediction = model(item.snapshot, item.adjacency)
                loss = (prediction - targets[item.start]).abs()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                errors = [abs(model(item.snapshot, item.adjacency).item() - targets[item.start])
                          for item in valid]
            score = float(np.mean(errors))
            if score < best_loss:
                best_loss = score
                best_state = copy.deepcopy(model.state_dict())
                best_params = {"lr": float(lr), "epoch": epoch + 1, "validation_MAE": score}
    if best_state is None:
        raise FloatingPointError("No finite validation loss in MOIGuide training")
    model.load_state_dict(best_state)
    return model.eval(), best_params


def _openness(seed, uid):
    # A user's draw is stable when a later prefix contains additional authors.
    digest = hashlib.blake2b(f"{seed}:{uid}".encode(), digest_size=8).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big"))
    draw = rng.normal(0.5, 0.2)
    while not 0 <= draw <= 1:
        draw = rng.normal(0.5, 0.2)
    return draw


@dataclass
class InteractionStep:
    opinions: np.ndarray
    human_increment: np.ndarray
    bot_increment: np.ndarray
    human_mask: np.ndarray
    diagnostics: dict


def _interactions(origin, events, stances, contacts, hours, seed, config):
    snap, cutoff = origin.snapshot, origin.start
    uid = {user: i for i, user in enumerate(snap.user_ids)}
    gid = {thread: j for j, thread in enumerate(snap.thread_ids)}
    n = len(uid)
    counts = np.zeros(n, dtype=int)
    totals = np.zeros(n)
    times = [[] for _ in range(n)]
    for event in events:
        if event["time"] >= cutoff:
            continue
        i = uid[event["user"]]
        times[i].append((event["time"] - cutoff) / hours)
        if event["has_text"] and event["id"] in stances:
            value = float(stances[event["id"]])
            if not math.isfinite(value) or abs(value) > 1:
                raise ValueError("Historical text stance estimates must be finite and in [-1,1]")
            totals[i] += value
            counts[i] += 1
    if counts.sum() == 0:
        raise ValueError(f"No historical text stance estimates at {cutoff}")
    opinions = np.divide(totals, counts, out=np.full(n, totals.sum() / counts.sum()),
                         where=counts > 0)
    # Confirmation may become available later than the historical interaction.
    known = [c for c in contacts if c["known_at"] < cutoff and c["time"] < cutoff]
    confirmed = {c["bot"] for c in known}
    human = np.array([user not in confirmed for user in snap.user_ids])
    alpha = np.array([_openness(seed, user) for user in snap.user_ids])
    activity = _activity(0.0, [np.sort(times_i) for times_i in times], config)
    # Algorithm 3 uses the neighbour set, with each sender weighted by recent activity.
    i, j = origin.adjacency.indices().numpy()
    eligible = human[i] & human[j]
    i, j = i[eligible], j[eligible]
    denominator = np.bincount(i, weights=activity[j], minlength=n)
    numerator = np.bincount(i, weights=activity[j] * (opinions[j] - opinions[i]), minlength=n)
    hh = alpha * np.divide(numerator, denominator, out=np.zeros(n), where=denominator > 0)

    members = snap.user_memberships.to_dense().numpy().astype(bool)
    members &= human[:, None]
    sizes = members.sum(axis=0)
    group_mean = np.divide(opinions @ members, sizes, out=np.zeros(len(gid)), where=sizes > 0)
    hb = np.zeros(n)
    used, triggered = 0, 0
    for c in known:
        if c["time"] < cutoff - hours:
            continue
        recipient, thread = uid.get(c["recipient"]), gid.get(c["thread"])
        if recipient is None or thread is None or not members[recipient, thread]:
            continue  # The contact does not supply an unobserved participant or discussion.
        xb = float(c["stance"])
        if not math.isfinite(xb) or abs(xb) > 1:
            raise ValueError("Confirmed bot contact stance must be finite and in [-1,1]")
        used += 1
        if xb - group_mean[thread] >= config.theta:
            hb[recipient] += xb - opinions[recipient]
            triggered += 1
    audit = {"observed_users": n, "own_expression_users": int(np.count_nonzero(counts)),
             "prefix_mean_proxy_users": int(np.count_nonzero(counts == 0)),
             "confirmed_contacts_used": used, "threshold_triggers": triggered,
             "HH_absolute_increment": float(np.abs(hh).sum()),
             "HB_absolute_increment": float(np.abs(hb).sum())}
    return InteractionStep(opinions, hh, hb, human, audit)


def _advance(origin, step, variant, config):
    after = step.opinions.copy()
    if variant != "no_human":
        after += step.human_increment
    if variant != "no_bot":
        after += step.bot_increment
    if variant == "fixed_network":
        return after, origin.adjacency, 0
    # Strengthen each qualifying distinct pair once, including previously absent
    # links. Chunking limits the temporary distance/mask to a block of rows.
    adjacency = origin.adjacency.to_dense()
    directed = 0
    for first in range(0, len(after), 256):
        last = min(len(after), first + 256)
        close = np.abs(after[first:last, None] - after[None, :]) < config.delta
        close &= step.human_mask[first:last, None] & step.human_mask[None, :]
        close[np.arange(last - first), np.arange(first, last)] = False
        directed += int(close.sum())
        adjacency[first:last].add_(torch.from_numpy(close).to(adjacency.dtype), alpha=config.gamma)
    return after, adjacency, directed // 2


def fit_moi_rows(data, labels, train_starts, valid_starts, test_starts, *,
                 hours, epochs, seed, dim, encode, stances, contacts, lrs,
                 topic_targets=None, horizon_hours=None):
    """Fit against train/validation window targets; predict test starts with no test labels.

    stances maps event IDs to text estimates from a training-only observation
    model. contacts carries observed, timestamped, verified bot interactions.
    A recent observed contact is carried into one next-window scenario step.
    No contact with a new user is generated. Fixed-network holds the graph at
    each rolling origin fixed for that one propagation step.
    """
    train_starts, valid_starts, test_starts = map(list, (train_starts, valid_starts, test_starts))
    starts = train_starts + valid_starts + test_starts
    if (not all((train_starts, valid_starts, test_starts))
            or any(a >= b for a, b in zip(starts, starts[1:]))):
        raise ValueError("Require three nonempty strictly chronological disjoint window lists")
    lrs = tuple(lrs)
    if epochs < 1 or not lrs or any(not math.isfinite(lr) or lr <= 0 for lr in lrs):
        raise ValueError("Supply positive epochs and finite positive learning rates")
    # Bound label access even if a caller mistakenly provides later annotations.
    if topic_targets is None:
        fit_events = [event for event in data["events"] if event["time"] < valid_starts[-1] + hours]
        targets = window_targets(fit_events, labels, hours)
    else:
        targets = {s: topic_targets[s] for s in train_starts + valid_starts}
    horizon_hours = horizon_hours or {}
    if any(t not in targets for t in train_starts + valid_starts):
        raise ValueError("Training and validation require an independently coded target per window")
    train = [_origin(data, t, dim, encode) for t in train_starts]
    valid = [_origin(data, t, dim, encode) for t in valid_starts]
    # With no new texts the loss and all its gradients are independent of the
    # post-update user adjacency. The common fit is therefore exactly the fit
    # for each mechanism deletion under matched initial weights and optimizer.
    full, full_params = _fit(train, valid, targets, dim, False, lrs, epochs, seed)
    user_only, user_params = _fit(train, valid, targets, dim, True, lrs, epochs, seed)
    keys = ("full", "user_only", "no_human", "fixed_network", "no_bot")
    predictions = {key: [] for key in keys}
    audits = []
    contacts = list(contacts or [])
    with torch.no_grad():
        for t in test_starts:
            origin = _origin(data, t, dim, encode)
            config = SimulationConfig(n_users=len(origin.snapshot.user_ids))
            step = _interactions(origin, data["events"], stances, contacts, horizon_hours.get(t, hours), seed, config)
            full_state = initialize_neural_state(full.encoder, origin.snapshot)
            audit = {"start": float(t), **step.diagnostics, "variants": {}}
            for key in keys:
                opinions, adjacency, changes = _advance(origin, step, key, config)
                if key == "user_only":
                    value = user_only(origin.snapshot, adjacency).item()
                else:
                    _, consensus = neural_step(full.encoder, full_state, adjacency, full.transitions)
                    value = consensus.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite {key} prediction at {t}")
                predictions[key].append(value)
                audit["variants"][key] = {
                    "strengthened_user_pairs": changes,
                    "absolute_user_movement": float(np.abs(opinions - step.opinions).sum())}
                if key not in ("full", "user_only") and value != predictions["full"][-1]:
                    raise RuntimeError("Fixed-text ablation equivalence failed")
            audits.append(audit)
    return predictions, {
        "full_fit": full_params, "user_only_fit": user_params,
        "mechanism_fits": "shared exactly: fixed-text readout and gradients are independent of A_uu'",
        "fixed_network": "freeze all observed relations at each forecast origin for one step",
        "initial_stances": "mean of earlier estimated expressions per author; prefix mean if unavailable",
        "openness": "N(0.5,0.2^2) truncated to [0,1]; seeded per user",
        "activity": "one round per target window; nu=1, beta=1, lookback=5 rounds",
        "user_edge_update": "delta=0.15, gamma=0.1", "bot_threshold": 0.2,
        "contact_rule": "reuse verified, prefix-known contacts from the preceding window only",
        "test_origin_audits": audits}
