"""Offline opinion and relation dynamics (manuscript Algorithms 3 and 4).

Every trajectory after t=0 is simulated. No account identification or online
actions are performed. The untrained group-mean diagnostic and the trained
neural readout are deliberately named separately in result metadata.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    topology: str = "BA"
    n_users: int = 32
    steps: int = 10
    R: int = 1
    L: int = 1
    theta: float = 0.2
    t0: int = 0
    strategy: str = "random"
    seed: int = 42
    human_interaction: bool = True
    bot_interaction: bool = True
    update_relations: bool = True
    bot_stance: float = 1.0
    delta: float = 0.15
    gamma: float = 0.1
    nu: float = 1.0
    beta: float = 1.0
    window: float = 5.0
    ba_m: int = 2
    ws_k: int = 4
    ws_probability: float = 0.1


@dataclass
class SimulationResult:
    opinions: np.ndarray
    consensus: np.ndarray
    contacts: np.ndarray
    triggered: np.ndarray
    initial_adjacency: np.ndarray
    final_adjacency: np.ndarray
    memberships: np.ndarray
    openness: np.ndarray
    metadata: dict

    @property
    def delta_consensus(self):
        return float(self.consensus[-1] - self.consensus[0])


def _check_config(c):
    integers = (c.n_users, c.steps, c.R, c.L, c.t0, c.seed, c.ba_m, c.ws_k)
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, bool) for v in integers):
        raise ValueError("Sizes, round counts, degrees and seed must be integers")
    if c.n_users < 1 or min(c.steps, c.R, c.L, c.t0, c.seed) < 0:
        raise ValueError("n_users must be positive and counts and seed nonnegative")
    if c.R > 0 and c.L > c.n_users:
        raise ValueError("A bot cannot contact more distinct users than n_users per step")
    if c.topology.upper() not in ("BA", "WS") or c.strategy not in ("random", "degree"):
        raise ValueError("Use topology BA/WS and strategy random/degree")
    scalars = (c.theta, c.bot_stance, c.delta, c.gamma, c.nu, c.beta, c.window, c.ws_probability)
    if not np.isfinite(scalars).all() or min(c.theta, c.delta, c.gamma) < 0:
        raise ValueError("Expected finite settings and nonnegative theta, delta and gamma")
    if min(c.nu, c.beta, c.window) <= 0 or not 0 <= c.ws_probability <= 1:
        raise ValueError("Expected positive activity parameters and WS probability in [0,1]")
    if c.ba_m < 1 or c.ws_k < 2 or c.ws_k % 2:
        raise ValueError("ba_m must be positive and ws_k must be a positive even degree")


def _demo_adjacency(c, rng):
    import networkx as nx

    n = c.n_users
    seed = int(rng.integers(2**31))
    if n <= 2:
        graph = nx.path_graph(n)
    elif c.topology.upper() == "BA":
        graph = nx.barabasi_albert_graph(n, min(c.ba_m, n - 1), seed=seed)
    else:
        degree = min(c.ws_k, 2 * ((n - 1) // 2))
        graph = nx.watts_strogatz_graph(n, degree, c.ws_probability, seed=seed)
    return nx.to_numpy_array(graph, nodelist=range(n))


def _demo_memberships(n, rng):
    # An overlapping discussion partition is an explicit demo assumption.
    k = min(n, max(2, int(np.sqrt(n))))
    groups = np.zeros((n, k), dtype=bool)
    users = rng.permutation(n)
    groups[users, np.arange(n) % k] = True
    bridge_users = users[: n // 4]
    groups[bridge_users, (np.arange(len(bridge_users)) + 1) % k] = True
    return groups


def _vector(value, n, name):
    a = np.array(value, dtype=float, copy=True)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain one finite value for each of the {n} users")
    return a


def _dense(value):
    return value.toarray() if hasattr(value, "toarray") else value


def _sample_openness(n, rng):
    draws = rng.normal(0.5, 0.2, n)
    invalid = (draws < 0) | (draws > 1)
    while invalid.any():
        draws[invalid] = rng.normal(0.5, 0.2, int(invalid.sum()))
        invalid = (draws < 0) | (draws > 1)
    return draws


def _activity(t, events, c):
    weights = np.full(c.n_users, c.nu, dtype=float)
    if events is not None:
        for j, times in enumerate(events):
            lo = np.searchsorted(times, t - c.window, side="right")
            hi = np.searchsorted(times, t, side="left")
            weights[j] += np.exp(-c.beta * (t - times[lo:hi])).sum()
    return weights


def run_simulation(config, *, initial_stances=None, stance_source=None,
                   adjacency=None, memberships=None, openness=None, event_times=None,
                   readout: Optional[Callable] = None):
    """Run paired, seedable offline scenarios on aligned user rows.

    adjacency is an undirected association matrix with zero diagonal.
    memberships is a binary N by K user/discussion incidence. event_times is
    one list of timestamps per user, expressed in simulation-round units
    relative to the origin (the Hawkes interval is open at both ends). Supply
    a factual provenance label with external stances, e.g. "human labels" or
    "text-model estimates". Absence of events means baseline activity only.

    readout(t, opinions, adjacency, memberships) returns a scalar. With no
    readout the output is a transparent discussion-mean diagnostic. contacts
    counts scheduled exposures; triggered counts those actually included in
    the HB increment. Row t describes the update from t to t+1.
    """
    c = config
    _check_config(c)
    n, T = c.n_users, c.steps
    seeds = np.random.SeedSequence(c.seed).spawn(5)
    network_rng, group_rng, stance_rng, openness_rng, contact_rng = map(np.random.default_rng, seeds)
    if initial_stances is None:
        if stance_source is not None:
            raise ValueError("stance_source requires supplied initial_stances")
        x0 = stance_rng.uniform(0.0, 1.0, n)
        stance_origin = "synthetic_uniform_demo"
    else:
        if not isinstance(stance_source, str) or not stance_source.strip():
            raise ValueError("Supply stance_source to identify the origin of initial_stances")
        x0 = _vector(initial_stances, n, "initial_stances")
        stance_origin = stance_source

    A = (_demo_adjacency(c, network_rng) if adjacency is None
         else np.array(_dense(adjacency), dtype=float, copy=True))
    if (A.shape != (n, n) or not np.isfinite(A).all() or (A < 0).any()
            or not np.array_equal(A, A.T) or np.any(np.diag(A))):
        raise ValueError("adjacency must be symmetric, finite, nonnegative, N by N, with zero diagonal")
    raw_groups = (_demo_memberships(n, group_rng) if memberships is None
                  else np.asarray(_dense(memberships)))
    if raw_groups.ndim != 2 or raw_groups.shape[0] != n or not np.isin(raw_groups, (0, 1)).all():
        raise ValueError("memberships must be an N by K binary array")
    groups = raw_groups.astype(bool)
    group_sizes = groups.sum(axis=0)
    if not groups.shape[1] or np.any(group_sizes == 0) or np.any(groups.sum(axis=1) == 0):
        raise ValueError("Each discussion needs participants and each user needs a contact context")
    group_weights = groups.astype(float) / group_sizes
    contexts = [np.flatnonzero(row) for row in groups]
    alpha = _sample_openness(n, openness_rng) if openness is None else _vector(openness, n, "openness")
    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("openness must lie in [0,1]")
    events = None
    if event_times is not None:
        if len(event_times) != n:
            raise ValueError("Provide one event_times sequence per user")
        events = [np.asarray(times, dtype=float) for times in event_times]
        if any(v.ndim != 1 or not np.isfinite(v).all() for v in events):
            raise ValueError("Interaction timestamps must be finite one-dimensional sequences")
        events = [np.sort(v) for v in events]

    x = np.empty((T + 1, n))
    x[0] = x0
    phi = np.empty(T + 1)
    contacts = np.zeros((T, n), dtype=np.int64)
    triggered = np.zeros_like(contacts)
    A0 = A.copy()
    for t in range(T + 1):
        if not np.isfinite(x[t]).all():
            raise FloatingPointError(f"Unbounded additive stance update overflowed at round {t}")
        group_means = x[t] @ group_weights
        phi[t] = group_means.mean() if readout is None else float(readout(t, x[t], A, groups))
        if not np.isfinite(phi[t]):
            raise FloatingPointError(f"Nonfinite consensus at round {t}")
        if t == T:
            break
        neighbors = A > 0
        dx = np.zeros(n)
        if c.human_interaction:
            activity = _activity(t, events, c)
            degree_weight = neighbors @ activity
            neighbor_mean = np.divide(neighbors @ (activity * x[t]), degree_weight,
                                      out=x[t].copy(), where=degree_weight > 0)
            dx = alpha * (neighbor_mean - x[t])
        if t >= c.t0 and c.L and c.R:
            degree = neighbors.sum(axis=1) if c.strategy == "degree" else None
            for _ in range(c.R):
                if degree is None:
                    selected = contact_rng.choice(n, size=c.L, replace=False)
                else:
                    # Within equal unweighted degree, randomize ties for each bot.
                    selected = np.lexsort((contact_rng.random(n), -degree))[:c.L]
                contacts[t, selected] += 1
                for i in selected:
                    choices = contexts[i]
                    g = choices[contact_rng.integers(len(choices))] if len(choices) > 1 else choices[0]
                    if c.bot_interaction and c.bot_stance - group_means[g] >= c.theta:
                        triggered[t, i] += 1
            dx += triggered[t] * (c.bot_stance - x[t])
        # The manuscript sums all qualifying contacts. No clipping or averaging.
        x[t + 1] = x[t] + dx
        if c.update_relations and c.gamma and c.delta:
            close = np.abs(x[t + 1, :, None] - x[t + 1, None, :]) < c.delta
            np.fill_diagonal(close, False)
            A += c.gamma * close

    metadata = {
        "trajectory_source": "offline_simulation",
        "initial_stance_source": stance_origin,
        "initial_network_source": "supplied" if adjacency is not None else f"synthetic_{c.topology.upper()}",
        "memberships_source": "supplied" if memberships is not None else "synthetic_overlapping_discussions",
        "openness_source": "supplied" if openness is not None else "seeded_truncated_normal",
        "activity_source": "supplied_event_times" if events is not None else "baseline_only",
        "contact_context": "uniform among the selected user's memberships",
        "opinion_bounds": "unclipped additive manuscript equation",
        "readout": getattr(readout, "readout_name", "caller_supplied") if readout is not None
                   else "untrained_equal_discussion_mean_of_user_stances",
        "seed": int(c.seed),
    }
    return SimulationResult(x, phi, contacts, triggered, A0, A.copy(), groups, alpha, metadata)


def observed_adjacency(user_ids, reply_edges):
    """Undirected count of visible reply/reshare links in the supplied prefix.

    Callers resolve (author_id, parent_author_id) using only records up to the
    forecast origin. Unknown or out-of-snapshot endpoints are not invented.
    Repeated edges add weight; isolated listed users keep their own rows.
    """
    ids = list(user_ids)
    index = {user: i for i, user in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("user_ids must be unique")
    adjacency = np.zeros((len(ids), len(ids)), dtype=float)
    for source, target in reply_edges:
        i, j = index.get(source), index.get(target)
        if i is not None and j is not None and i != j:
            adjacency[i, j] += 1
            adjacency[j, i] += 1
    return adjacency


@dataclass
class NeuralState:
    """Entity views and the two text relations retained across rounds."""
    users: object
    texts: object
    groups: object
    user_text: object
    text_group: object


def initialize_neural_state(model, snapshot):
    """Encode an observed prefix once, retaining the autograd graph."""
    views = model.encode(snapshot)
    return NeuralState(views.users, views.texts, views.groups,
                       snapshot.author_text.to(views.texts),
                       snapshot.text_memberships.to(views.texts))


def _inverse_sqrt(degrees):
    import torch

    if not torch.isfinite(degrees).all() or (degrees < 0).any():
        raise ValueError("Symmetric degree normalization needs finite nonnegative row sums")
    # Avoid computing rsqrt(0) inside an unused differentiable branch.
    positive = degrees > 0
    safe = torch.where(positive, degrees, torch.ones_like(degrees))
    return safe.rsqrt() * positive


def _gram_propagation(incidence, features):
    """S(B.T @ B) @ features, without constructing a square text matrix."""
    transpose = incidence.transpose(0, 1)
    ones = features.new_ones((features.shape[0], 1))
    inverse = _inverse_sqrt(transpose @ (incidence @ ones))
    return inverse * (transpose @ (incidence @ (inverse * features)))


def neural_step(model, state, adjacency, propagation_weights, *,
                new_text_embeddings=None, updated_user_embeddings=None, activation=None):
    """Algorithm 4 relational propagation and equal-discussion neural readout.

    Inputs and output (new_state, consensus) retain PyTorch gradients. Supply
    the already updated N by N adjacency and three trainable d by d matrices
    (W_u, W_p, W_g). The known user-text and text-group blocks are retained.
    New text rows, if expressly supplied, get cosine user associations and
    single-best cosine group assignment. At a forecast origin do not pass
    future observed texts. With fixed text blocks the newly updated user
    adjacency enters the user stream only, as in the printed equation.
    """
    import torch
    from torch.nn import functional as F

    if activation is None:
        activation = torch.relu
    w_u, w_p, w_g = propagation_weights
    u, p, g = state.users, state.texts, state.groups
    if not isinstance(adjacency, torch.Tensor):
        adjacency = torch.as_tensor(_dense(adjacency), device=u.device, dtype=u.dtype)
    else:
        adjacency = adjacency.to(u)
    if adjacency.shape != (u.shape[0], u.shape[0]):
        raise ValueError("adjacency rows must match the encoded users")
    inverse = _inverse_sqrt(adjacency @ u.new_ones((len(u), 1)) + 1)
    scaled = inverse * u
    new_users = activation((inverse * (adjacency @ scaled + scaled)) @ w_u)
    user_text, text_group = state.user_text, state.text_group
    if new_text_embeddings is not None and len(new_text_embeddings):
        incoming = torch.as_tensor(new_text_embeddings, device=p.device, dtype=p.dtype)
        if incoming.ndim != 2 or incoming.shape[1] != p.shape[1]:
            raise ValueError("new_text_embeddings must be a matrix aligned to the text representation")
        updated = new_users if updated_user_embeddings is None else updated_user_embeddings
        if updated.shape != u.shape:
            raise ValueError("updated_user_embeddings must be aligned to all user rows")
        normalized = F.normalize(incoming, dim=1)
        new_assoc = F.normalize(updated, dim=1) @ normalized.T
        assignment = (normalized @ F.normalize(g, dim=1).T).argmax(dim=1)
        new_group = F.one_hot(assignment, num_classes=g.shape[0]).to(p)
        user_text = torch.cat((user_text.to_dense(), new_assoc), dim=1)
        text_group = torch.cat((text_group.to_dense(), new_group), dim=0)
        p = torch.cat((p, incoming), dim=0)
    new_texts = activation(_gram_propagation(user_text, p) @ w_p)
    new_groups = activation(_gram_propagation(text_group, g) @ w_g)
    next_state = NeuralState(new_users, new_texts, new_groups, user_text, text_group)
    return next_state, model.readout(new_groups, new_texts, text_group)


def make_neural_readout(model, snapshot, *, propagation_weights=None, new_texts=None,
                        user_embedding_update=None, freeze_relations=False):
    """Build an inference-only callable for run_simulation with snapshot row order.

    new_texts(t) may return freshly available text embeddings for step t (t>=1).
    user_embedding_update(t, opinions, prev_users) optionally supplies aligned
    user embeddings for the new-text cosine rule if an external observation
    model maps scalar stances to embeddings. The manuscript does not specify
    such a mapping. Omitting propagation weights selects explicitly untrained
    identity matrices. Set model.eval() for inference before calling.
    """
    import torch

    if freeze_relations and new_texts is not None:
        raise ValueError("Fixed initial relations cannot admit new text nodes")
    state = weights = initial_adj = None
    last_t = -1

    def readout(t, opinions, adjacency, memberships):
        nonlocal state, weights, initial_adj, last_t
        with torch.no_grad():
            if t == 0:
                state = initialize_neural_state(model, snapshot)
                expected = snapshot.user_memberships.to_dense().detach().cpu().numpy()
                if len(opinions) != len(state.users) or not np.array_equal(memberships, expected):
                    raise ValueError("Simulation users and groups must align with the encoded snapshot")
                initial_adj = np.array(adjacency, copy=True) if freeze_relations else None
                weights = propagation_weights
                if weights is None:
                    weights = tuple(torch.eye(v.shape[1], dtype=v.dtype, device=v.device)
                                    for v in (state.users, state.texts, state.groups))
                value = model.readout(state.groups, state.texts, state.text_group)
            else:
                if state is None or last_t != t - 1:
                    raise ValueError("Neural trajectory must start at 0 and advance one step per call")
                incoming = new_texts(t) if new_texts is not None else None
                updated = None
                if incoming is not None and user_embedding_update is not None:
                    updated = user_embedding_update(t, opinions, state.users)
                state, value = neural_step(model, state, initial_adj if freeze_relations else adjacency,
                                           weights, new_text_embeddings=incoming,
                                           updated_user_embeddings=updated)
            last_t = t
            return float(value.item())

    readout.readout_name = ("neural_algorithm4_supplied_propagation_weights" if propagation_weights is not None
                            else "neural_algorithm4_untrained_identity_propagation")
    return readout
