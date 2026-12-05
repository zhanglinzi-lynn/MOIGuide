"""One-window adaptations of three published individual-opinion models.

Sources: Dandekar et al. (2013), doi:10.1073/pnas.1217220110; Baumann et al.
(2020), doi:10.1103/PhysRevLett.124.048301; Neuhäuser et al. (2020),
doi:10.1103/PhysRevE.101.032310. The observation model and time discretization
below are benchmark choices. The original studies do not provide fitted weights
or evaluated predictions for the five MOIGuide series.
"""
from collections import defaultdict

import numpy as np

from evaluation import observed_references


CLASSICAL_GRIDS = {
    "biased_assimilation": [{"bias": b} for b in (0.0, 0.5, 1.0, 2.0)],
    "activity_driven": [{"homophily": b, "strength": k}
                        for b in (0.0, 1.0) for k in (0.5, 1.5)],
    "three_body": [{"reinforcement": lam, "step": h}
                   for lam in (0.0, -1.0, -2.0) for h in (0.25, 0.75)],
}


def _biased_assimilation(x, interactions, bias=1.0):
    """Dandekar's synchronous update on observed undirected contact counts.

    Self-weight is one. Input and output use the paper's benchmark stance scale
    [-1, 1]; the dynamics itself operates on [0, 1].
    """
    if not np.isfinite(bias) or bias < 0:
        raise ValueError("bias must be finite and nonnegative")
    positive = (x + 1.0) / 2.0
    neighbor_mass = np.zeros_like(x)
    support = np.zeros_like(x)
    for i, j in interactions:
        if i != j:
            neighbor_mass[i] += 1
            neighbor_mass[j] += 1
            support[i] += positive[j]
            support[j] += positive[i]
    pro = positive**bias * support
    con = (1 - positive)**bias * (neighbor_mass - support)
    return 2 * (positive + pro) / (1 + pro + con) - 1


def _activity_driven(x, counts, homophily=1.0, strength=1.0):
    """Baumann's Eq. (1)–(2), averaged over the one-contact temporal network.

    Set m=1, reciprocity=.5 and controversy=1. Estimate each activation
    probability as its observed event count divided by the prefix maximum.
    Regularize opinion distances below .01 for tied/quantized observations.
    Given the initial states this computes the exact expected directed adjacency
    for one draw of this network, then takes a single Euler step of length .25.
    """
    if not np.isfinite([homophily, strength]).all() or min(homophily, strength) < 0:
        raise ValueError("homophily and strength must be finite and nonnegative")
    n = len(x)
    step = 0.25
    if n == 1:
        return (1 - step) * x
    activity = counts / counts.max()
    normalization = np.empty(n)

    def affinity(start, stop):
        distance = np.abs(x[start:stop, None] - x)
        weights = np.maximum(distance, .01) ** -homophily
        weights[np.arange(stop - start), np.arange(start, stop)] = 0.0
        return weights

    # Accumulate row blocks to avoid storing a dense N by N temporal graph.
    block = 128
    for start in range(0, n, block):
        stop = min(n, start + block)
        normalization[start:stop] = affinity(start, stop).sum(axis=1)
    rate = activity / normalization
    signals = np.tanh(x)
    influence = np.zeros_like(x)
    for start in range(0, n, block):
        stop = min(n, start + block)
        weights = affinity(start, stop)
        # An active source j influences its chosen recipient i. If i selects j,
        # i can also receive a reciprocal signal from j. Count joint edges once.
        incoming = weights * rate[None, :]
        reciprocal = 0.5 * weights * rate[start:stop, None]
        influence[start:stop] = (incoming + (1 - incoming) * reciprocal) @ signals
    return x + step * (-x + strength * influence)


def _three_body(x, discussions, reinforcement=-1.0, step=0.25):
    """Neuhäuser's Eq. (15) with s(d)=exp(reinforcement*d).

    Each observed discussion contributes one hyperedge instance per distinct
    member triple. Repeated joint participation adds another instance. One
    global degree-based step size keeps the Euler update a convex combination
    and preserves the relative rates of highly and weakly connected members.
    """
    if not np.isfinite([reinforcement, step]).all() or abs(reinforcement) > 50 or not 0 < step <= 1:
        raise ValueError("Use a finite reinforcement in [-50, 50] and step in (0, 1]")
    drift = np.zeros_like(x)
    mass = np.zeros_like(x)
    for group in discussions:
        if len(group) < 3:
            continue
        indices = np.asarray(sorted(group, key=x.__getitem__), dtype=int)
        values = x[indices]
        # For focal i, the sum over pairs (j,k) excluding i is the sum over all
        # pairs minus pairs incident to i. On sorted states the exponential
        # distance kernel is separable to the left and right of each focal i.
        left = np.exp(-reinforcement * values)
        right = np.exp(reinforcement * values)

        def left_sum(v):
            return np.r_[0.0, np.cumsum(v[:-1])]

        def right_sum(v):
            return np.r_[np.cumsum(v[:0:-1])[::-1], 0.0]

        incident = right * left_sum(left) + left * right_sum(right)
        neighbor_sum = right * left_sum(left * values) + left * right_sum(right * values)
        incident_opinions = values * incident + neighbor_sum
        pair_mass = np.maximum(0.0, incident.sum() / 2 - incident)
        pair_opinions = incident_opinions.sum() / 2 - incident_opinions
        drift[indices] += pair_opinions - 2 * values * pair_mass
        mass[indices] += 2 * pair_mass
    # The two orders (j,k) and (k,j) in the original tensor multiply both the
    # drift and this global time-scale factor by two, cancelling in the update.
    return x + step * drift / mass.max() if mass.max() > 0 else x.copy()


def predict_classical(name, events, cutoff, stances, *, params=None, seed=7, author_balanced=False):
    """Return next-window topic consensus from events with time strictly below cutoff.

    stances maps event IDs to estimates on [-1,1] supplied by a text scorer fit
    on training data. An author's initial state is the mean of their scored
    expressions in the prefix. For authors without a score, use the prefix's
    overall scored-expression mean. The output weights the known expressive
    texts equally within each discussion, then the nonempty discussions equally.
    The activity model is integrated in expectation, so all three predictions are
    deterministic and accept seed for consistency with the benchmark interface.
    """
    if name not in CLASSICAL_GRIDS:
        raise ValueError(f"Unknown classical baseline: {name}")
    if not np.isfinite(cutoff):
        raise ValueError("cutoff must be finite")
    prefix = [e for e in events if e["time"] < cutoff]
    authors = sorted({e["user"] for e in prefix})
    index = {uid: i for i, uid in enumerate(authors)}
    posted = np.zeros(len(authors), dtype=int)
    sums = np.zeros(len(authors))
    scored = np.zeros(len(authors), dtype=int)
    groups = defaultdict(set)
    expressions = defaultdict(list)
    for e in prefix:
        i = index[e["user"]]
        posted[i] += 1
        memberships = {e["thread"], *e.get("threads", [])}
        for key in memberships:
            groups[key].add(i)
            if e["has_text"]:
                expressions[key].append(i)
        if e["has_text"] and e["id"] in stances:
            score = float(stances[e["id"]])
            if not np.isfinite(score) or not -1 <= score <= 1:
                raise ValueError("Visible event stance estimates must be finite and in [-1,1]")
            sums[i] += score
            scored[i] += 1
    if not scored.any():
        raise ValueError("No scored historical expression before this cutoff")
    fallback = np.full(len(authors), sums.sum() / scored.sum())
    x = np.divide(sums, scored, where=scored > 0, out=fallback)
    params = params or {}
    if name == "biased_assimilation":
        pairs = ((index[c["user"]], index[p["user"]]) for c, _, p in observed_references(prefix))
        updated = _biased_assimilation(x, pairs, **params)
    elif name == "activity_driven":
        updated = _activity_driven(x, posted, **params)
    else:
        updated = _three_body(x, groups.values(), **params)
    # The AD model has unbounded latent states. Project each forecast to the
    # benchmark's observed stance scale before aggregating individual forecasts.
    updated = np.clip(updated, -1.0, 1.0)
    if author_balanced:
        return float(np.mean([updated[sorted(set(writers))].mean() for writers in expressions.values()]))
    return float(np.mean([updated[writers].mean() for writers in expressions.values()]))
