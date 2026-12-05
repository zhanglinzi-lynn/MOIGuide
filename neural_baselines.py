"""SINN and UniGO on the paper's rolling, one-window consensus task.

SINN uses the no-profile, low-rank DeGroot branch described by Okawa and
Iwata: https://github.com/mayaokawa/opinion_dynamics/tree/32441421a9a012acc64b206f73a2b6525580e3ce
UniGO follows Li et al.'s MemPooling + GraphSAGE + shared refiner:
https://github.com/Lihaogx/UniGO/tree/11393c87fc49e7fbf3a9f2cbe9d009034b306cfd
See https://doi.org/10.1145/3534678.3539228 and https://doi.org/10.1145/3696410.3714636.
"""
import copy
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from evaluation import visible_edges, window_targets
from group_windows import locate_windows


@dataclass
class Prefix:
    users: tuple
    weights: torch.Tensor
    trajectory: torch.Tensor
    edges: torch.Tensor


def _prefix(events, stances, cutoff, hours, lookback=10, *, author_balanced=False):
    """Matrices on already visible authors. Never use a future speaker roster."""
    past = [e for e in events if e["time"] < cutoff]
    users = tuple(sorted({e["user"] for e in past}))
    index = {u: i for i, u in enumerate(users)}
    writers = defaultdict(list)
    # Column zero accumulates all observations BEFORE the lookback as a warm start.
    sums = torch.zeros(len(users), lookback + 1)
    counts = torch.zeros_like(sums)
    for e in past:
        i = index[e["user"]]
        groups = {e["thread"], *e.get("threads", ())}
        if not e["has_text"]:
            continue
        for g in groups:
            writers[g].append(i)
        if e["id"] not in stances:
            continue
        value = float(stances[e["id"]])
        if not math.isfinite(value) or abs(value) > 1:
            raise ValueError("Text-derived historical stances must be finite and in [-1,1].")
        j = max(0, min(lookback, 1 + math.floor((e["time"] - cutoff) / hours) + lookback))
        sums[i, j] += value
        counts[i, j] += 1
    if not writers:
        raise ValueError("No expressive discussion before forecast origin.")
    weights = torch.zeros(len(users))
    for rows in writers.values():
        if author_balanced:
            rows = sorted(set(rows))
        weights += torch.bincount(torch.tensor(rows), minlength=len(users)) / (len(writers) * len(rows))
    # Each historical bin uses that user's mean cumulative estimated opinion,
    # or the matching historical population mean; no backwards interpolation.
    totals, n = sums.cumsum(1), counts.cumsum(1)
    global_mean = totals.sum(0) / n.sum(0).clamp_min(1)
    states = torch.where(n > 0, totals / n.clamp_min(1), global_mean[None, :])
    pairs = set()
    for u, v in visible_edges(past, cutoff):
        if u != v:
            pairs.update(((index[u], index[v]), (index[v], index[u])))
    edges = torch.tensor(sorted(pairs), dtype=torch.long).reshape(-1, 2).T.contiguous()
    return Prefix(users, weights, (states[:, 1:] + 1) / 2, edges)


def _network(first, width, depth):
    layers = [first, nn.Tanh()]
    for _ in range(depth - 1):
        layers.extend((nn.Linear(width, width), nn.Tanh()))
    return nn.Sequential(*layers)


class SINN(nn.Module):
    """Latent opinion f(u,t), categorical decoder and low-rank ODE residual."""
    def __init__(self, n_users, width=12, depth=5, rank=1):
        super().__init__()
        self.users = _network(nn.Embedding(n_users, width), width, depth)
        self.times = _network(nn.Linear(1, width), width, depth)
        self.combine = nn.Sequential(_network(nn.Linear(2 * width, width), width, depth),
                                     nn.Linear(width, 1), nn.Tanh())
        self.categories = nn.Linear(1, 3)
        self.M = nn.Parameter(torch.rand(n_users, rank) / n_users)
        self.Q = nn.Parameter(torch.rand(n_users, rank) / n_users)

    def latent(self, ids, times):
        return self.combine(torch.cat((self.users(ids), self.times(times)), dim=1))

    def loss(self, ids, times, y):
        ce = F.cross_entropy(self.categories(self.latent(ids, times)), y)
        tau = torch.rand(1, 1, requires_grad=True)
        users = torch.arange(len(self.M))
        z = self.latent(users, tau.expand(len(users), 1))
        u = torch.randint(len(users), (1,))
        slope, = torch.autograd.grad(z[u].sum(), tau, create_graph=True)
        # DeGroot ODE excludes self, cf. Eq. (6); avoid forming dense U x U.
        m, q = self.M.abs()[u], self.Q.abs()
        rhs = m @ (q.T @ z) - (m * q[u]).sum() * z[u]
        return ce + 0.1 * (slope - rhs).square().mean() + 0.1 * (self.M.norm() + self.Q.norm())

    def at(self, users, id_map, scaled_time):
        ids = torch.arange(len(id_map))
        logits = self.categories(self.latent(ids, torch.full((len(ids), 1), scaled_time)))
        probability = logits.softmax(1)
        means = probability[:, 2] - probability[:, 0]
        # SINN is transductive. A first-time participant has no fitted ID vector.
        # Use the model's training-user mixture until a supervised refit is made.
        all_means = torch.cat((means, means.mean().reshape(1)))
        return all_means[[id_map.get(u, len(id_map)) for u in users]]


class _GraphSAGE(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin_l = nn.Linear(in_dim, out_dim)
        self.lin_r = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edges):
        source, target = edges
        neighbors = torch.zeros_like(x).index_add_(0, target, x[source])
        degrees = torch.bincount(target, minlength=len(x)).clamp_min(1)
        return self.lin_r(x) + self.lin_l(neighbors / degrees[:, None])


class _MemoryPool(nn.Module):
    """Student-t assignment heads; single-graph form of UniGO Eqs. (10)-(13)."""
    def __init__(self, width, heads=4, clusters=10):
        super().__init__()
        self.k = nn.Parameter(torch.empty(heads, clusters, width).uniform_(-1, 1))
        self.conv = nn.Conv2d(heads, 1, 1, bias=False)
        self.lin = nn.Linear(width, width, bias=False)

    def forward(self, x):
        distances = torch.cdist(x.unsqueeze(0), self.k).square()
        affinity = (1 + distances).reciprocal()
        s = self.conv((affinity / affinity.sum(-1, keepdim=True))[None, :])[0, 0].softmax(-1)
        return self.lin(s.T @ x), s


class _Refiner(nn.Module):
    def __init__(self, lookback, horizon, width):
        super().__init__()
        self.mlp_X = nn.Sequential(nn.Linear(lookback, width), nn.Tanh(), nn.Dropout(0.1))
        self.mlp_Y = nn.Sequential(nn.Linear(horizon, width), nn.Tanh(), nn.Dropout(0.1))
        self.mlp_out = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Dropout(0.1),
                                     nn.Linear(width, horizon), nn.Sigmoid())

    def forward(self, x, coarse):
        return self.mlp_out(torch.cat((self.mlp_X(x), self.mlp_Y(coarse)), dim=1))


class UniGO(nn.Module):
    """Shared-refiner PoolingV2 from the authors' real-data configuration."""
    def __init__(self, horizon=1, width=16):
        super().__init__()
        self.pool = _MemoryPool(width)
        self.repr_net_x = nn.Sequential(nn.Linear(10, width), nn.Tanh(), nn.Dropout(0.1), nn.LayerNorm(width))
        self.graphsage = _GraphSAGE(width, width)
        self.repr_net_super = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Dropout(0.1), nn.LayerNorm(width))
        self.Backbone = nn.Module()
        self.Backbone.layers = nn.ModuleList((_GraphSAGE(width, width), _GraphSAGE(width, width),
                                              _GraphSAGE(width, horizon)))
        self.shaped_refiner = _Refiner(10, horizon, width)
        self.mlp_refine = nn.Sequential(nn.Linear(horizon, width), nn.ReLU(), nn.Dropout(0.1),
                                        nn.Linear(width, horizon), nn.Sigmoid())

    def forward(self, prefix):
        x, edges = prefix.trajectory, prefix.edges
        nodes = self.graphsage(self.repr_net_x(x), edges).tanh()
        pooled, s = self.pool(nodes)
        coarse = self.repr_net_super(pooled)
        # Source PoolingV2 uses the support of S.T @ A @ S. All assignments are
        # strictly positive: one nonzero edge connects every supernode pair.
        k = len(coarse)
        links = (torch.cartesian_prod(torch.arange(k), torch.arange(k)).T
                 if edges.numel() else torch.empty((2, 0), dtype=torch.long))
        for layer in self.Backbone.layers[:-1]:
            coarse = layer(coarse, links).relu()
        coarse = self.Backbone.layers[-1](coarse, links)
        unit = self.mlp_refine(self.shaped_refiner(x, s @ coarse))
        return unit[:, 0] * 2 - 1, s

    @classmethod
    def from_checkpoint(cls, path):
        """Read only tensors from the authors' shape-refinement PoolingV2 checkpoint."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        params = saved.get("state_dict", saved)
        params = {k.removeprefix("model."): v for k, v in params.items()}
        model = cls(horizon=90)
        required = model.state_dict()
        missing = sorted(required.keys() - params.keys())
        if missing:
            raise ValueError(f"UniGO PoolingV2 checkpoint misses shared-refiner parameters: {missing[:3]}")
        model.load_state_dict({key: params[key] for key in required})
        return model


@dataclass
class NeuralPredictor:
    model: nn.Module
    events: list
    stances: dict
    hours: float
    train_end: float
    user_map: dict
    metadata: dict

    author_balanced: bool = False

    def predict(self, cutoff, horizon_hours=None):
        hours = self.hours if horizon_hours is None else horizon_hours
        self.model.eval()
        with torch.no_grad():
            prefix = _prefix(self.events, self.stances, cutoff, hours, author_balanced=self.author_balanced)
            if isinstance(self.model, SINN):
                midpoint = (cutoff + hours / 2) / self.train_end
                values = self.model.at(prefix.users, self.user_map, midpoint)
            else:
                values, _ = self.model(prefix)
            return float(prefix.weights @ values)


def fit_neural_baseline(name, data, labels, train_starts, valid_starts, *, hours, epochs=8,
                        seed=7, stances=None, unigo_checkpoint=None, group_fit=None):
    """Train/validate on supplied windows. The returned predictor retains no gold labels.

    stances: event_id -> text estimate from a training-only mapping, never held-out
    annotations. UniGO uses cumulative mean historical user stances. SINN forecasts
    the category expectation at the *predeclared* midpoint of each next window.
    """
    if name not in ("sinn", "unigo") or not math.isfinite(hours) or hours <= 0 or epochs < 1:
        raise ValueError("Use sinn or unigo, positive hours and epochs.")
    train_starts, valid_starts = tuple(train_starts), tuple(valid_starts)
    if not train_starts or not valid_starts:
        raise ValueError("Need nonempty train and validation windows.")
    train_end = max(train_starts) + hours if group_fit is None else group_fit[max(train_starts)].end
    if train_end > min(valid_starts):
        raise ValueError("Disjoint, chronological train and validation windows are required.")
    events = data["events"]
    if unigo_checkpoint is not None and name != "unigo":
        raise ValueError("Pass a UniGO checkpoint only for the UniGO baseline.")
    if name == "unigo" and stances is None:
        raise ValueError("UniGO needs training-only text estimates for the historical trajectory.")
    stances = stances if name == "unigo" else {}
    torch.manual_seed(seed)
    # Restrict labels before any target lookup; test gold never enters estimation.
    all_starts = set((*train_starts, *valid_starts))
    if group_fit is None:
        event_origin = {e["id"]: math.floor(e["time"] / hours) * hours for e in events}
        fit_hours = {s: hours for s in all_starts}
    else:
        event_origin = locate_windows(events, group_fit)
        fit_hours = {s: group_fit[s].forecast_hours for s in all_starts}
    coded = [e for e in events if event_origin.get(e["id"]) in all_starts
             and e["id"] in labels and e["has_text"]]
    training = set(train_starts)
    train_posts = [e for e in coded if event_origin[e["id"]] in training]
    if not train_posts:
        raise ValueError("Training windows have no labelled expressive events.")
    targets_by_window = (window_targets(coded, labels, hours) if group_fit is None
                         else {s: group_fit[s].target for s in all_starts})
    uid = {u: i for i, u in enumerate(sorted({e["user"] for e in train_posts}))}
    source = "https://github.com/"
    if name == "sinn":
        model = SINN(len(uid))
        metadata = {"variant": "SINN-DeGroot", "profile": False, "pretraining": "none",
                    "collocation": "training time only", "class_readout": "P(+1)-P(-1) at window midpoint",
                    "cold_start": "mean prediction across training users",
                    "source": source + "mayaokawa/opinion_dynamics/tree/32441421a9a012acc64b206f73a2b6525580e3ce"}
    else:
        model = UniGO() if unigo_checkpoint is None else UniGO.from_checkpoint(unigo_checkpoint)
        metadata = {"variant": "UniGO_s" if unigo_checkpoint is None else "UniGO (checkpoint, first horizon)",
                    "pretraining": "none" if unigo_checkpoint is None else "externally supplied checkpoint",
                    "history": "10 prefix bins, cumulative user means of training-only text estimates",
                    "source": source + "Lihaogx/UniGO/tree/11393c87fc49e7fbf3a9f2cbe9d009034b306cfd"}
    predictor = NeuralPredictor(model, events, stances, hours, train_end, uid, metadata, group_fit is not None)
    if unigo_checkpoint is not None:
        metadata["checkpoint_sha256"] = hashlib.sha256(Path(unigo_checkpoint).read_bytes()).hexdigest()
        metadata["target_dataset_fit"] = "none (direct transfer)"
        return predictor

    if name == "sinn":
        ids = torch.tensor([uid[e["user"]] for e in train_posts])
        times = torch.tensor([e["time"] / train_end for e in train_posts]).float()[:, None]
        classes = torch.tensor([int(labels[e["id"]]) + 1 for e in train_posts])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    else:
        batches = []
        by_window = defaultdict(lambda: defaultdict(list))
        for e in train_posts:
            by_window[event_origin[e["id"]]][e["user"]].append(labels[e["id"]])
        for start in train_starts:
            prefix = _prefix(events, stances, start, fit_hours[start], author_balanced=group_fit is not None)
            targets = by_window[start]
            rows = [i for i, u in enumerate(prefix.users) if u in targets]
            individual_truth = [sum(targets[prefix.users[i]]) / len(targets[prefix.users[i]]) for i in rows]
            batches.append((prefix, targets_by_window[start], rows, torch.tensor(individual_truth).float()))
        metadata.update({
            "loss": "unit-scale topic MSE + 0.25 * optional returning-user MSE + assignment KL",
            "topic_target": ("equal authors within discussion, equal discussions" if group_fit is not None
                             else "equal-discussion mean over all scored expressions in next window"),
            "returning_user_weight": 0.25,
            "training_windows": len(batches),
            "windows_with_returning_user_targets": sum(bool(rows) for _, _, rows, _ in batches),
            "returning_user_window_targets": sum(len(rows) for _, _, rows, _ in batches),
        })
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best_error, best = math.inf, None
    for epoch in range(epochs):
        model.train()
        if name == "sinn":
            for batch in torch.randperm(len(ids)).split(256):
                optimizer.zero_grad()
                model.loss(ids[batch], times[batch], classes[batch]).backward()
                optimizer.step()
        else:
            for prefix, topic_truth, rows, individual_truth in batches:
                optimizer.zero_grad()
                values, s = model(prefix)
                target = s.square() / s.sum(0).clamp_min(1e-15)
                target = target / target.sum(1, keepdim=True)
                # MemPooling.kl_loss on a single graph (original batch dimension = 1).
                kl = F.kl_div(s.clamp_min(1e-15).log(), target, reduction="sum")
                # Published model learns in [0,1], while the topic is scored on [-1,1].
                # All windows supervise the next topic consensus, including those
                # whose next expressions come exclusively from first-time authors.
                error = prefix.weights @ values - topic_truth
                loss = (error / 2).square() + kl
                if rows:
                    loss = loss + 0.25 * F.mse_loss(values[rows] / 2, individual_truth / 2)
                loss.backward()
                optimizer.step()
        error = sum(abs(predictor.predict(t, fit_hours[t]) - targets_by_window[t]) for t in valid_starts) / len(valid_starts)
        if error < best_error:
            best_error, best = error, copy.deepcopy(model.state_dict())
            metadata["selected_epoch"] = epoch + 1
    if best is None:
        raise ValueError(f"{name} produced no finite validation score.")
    model.load_state_dict(best)
    model.eval()
    return predictor
