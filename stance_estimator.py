"""Estimate historical text stances on the training label scale without target-window annotations."""
import math

import numpy as np

from features import _semantics


def fit_text_stances(data, labels, train_end, *, dim, encode=None, penalty=1.0):
    """Fit ridge to individual training expressions; apply the frozen map to each text separately."""
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("The ridge penalty must be finite and positive.")
    texts = [event for event in data["events"] if event["has_text"]]
    matrix, info = _semantics(texts, dim, encode)
    if info["missing_zero"]:
        raise ValueError("Provide a text representation for every expressive event.")
    x = matrix.cpu().numpy().astype(float)
    rows = [i for i, e in enumerate(texts) if e["time"] < train_end and e["id"] in labels]
    if not rows:
        raise ValueError("No scored training expressions to calibrate historical stances.")
    y = np.asarray([labels[texts[i]["id"]] for i in rows], dtype=float)
    train = x[rows]
    mean = train.mean(axis=0)
    z = train - mean
    y0 = float(y.mean())
    if len(rows) < dim:
        coef = z.T @ np.linalg.solve(z @ z.T + penalty * np.eye(len(rows)), y - y0)
    else:
        coef = np.linalg.solve(z.T @ z + penalty * np.eye(dim), z.T @ (y - y0))
    scores = np.clip((x - mean) @ coef + y0, -1, 1)
    return {event["id"]: float(score) for event, score in zip(texts, scores)}
