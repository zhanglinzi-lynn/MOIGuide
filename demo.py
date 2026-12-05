"""Run MOIGuide on an anonymized platform prefix and simulate subsequent offline rounds."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch

from evaluation import load_dataset, scenario_metrics, visible_edges
from features import build_snapshot
from simulation import SimulationConfig, make_neural_readout, observed_adjacency, run_simulation
from train import Forecaster, series_time_reference, text_inputs


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "demo" / "weibo.json"


def checkpoint_chronology(data, weights, cutoff):
    """Classify an earlier origin only when its hours are comparable to model selection."""
    end = weights.get("last_validation_window_end")
    if weights.get("platform") != data["platform"]:
        status = "different_platform"
    elif end is None or not weights.get("time_reference"):
        status = "selection_chronology_unavailable"
    elif series_time_reference(data, end) != weights["time_reference"]:
        status = "unverified_time_reference"
    else:
        status = "replay" if cutoff < end else "at_or_after_validation_end"
    return {"forecast_origin_hours": cutoff, "last_validation_window_end": end, "status": status}


def run(args):
    data = load_dataset(args.data)
    events = data["events"]
    cutoff = (math.nextafter(max(e["time"] for e in events), math.inf)
              if args.cutoff is None else args.cutoff)
    dim, feature_source, encoder_id, encode = text_inputs(data, getattr(args, "bert_dir", None))
    if not math.isfinite(args.step_hours) or args.step_hours <= 0:
        raise ValueError("--step-hours must be finite and positive.")
    torch.manual_seed(args.seed)
    if args.checkpoint:
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if (weights.get("format_version") != 1 or weights.get("embedding_dim") != dim
                or weights.get("embedding_source") != feature_source):
            raise ValueError("Checkpoint has a different format, feature source or embedding width.")
        if weights.get("encoder_id") != encoder_id:
            raise ValueError("BERT checkpoint identity mismatch. Use the same local BERT weights and "
                             "tokenizer used during training.")
        model = Forecaster(dim, weights["hidden_dim"], weights["layers"], weights["user_only"])
        model.load_state_dict(weights["model"])
        weight_source = {"source": "checkpoint", "training_platform": weights["platform"],
                         "training_targets": weights["target_source"],
                         "chronology": checkpoint_chronology(data, weights, cutoff)}
    else:
        model = Forecaster(dim)
        weight_source = {"source": "seeded_untrained_demo"}
    snapshot = build_snapshot(data, cutoff, embedding_dim=dim, encoder=encode)
    if not snapshot.has_readout:
        raise ValueError("No expressive text before cutoff; choose a later origin.")
    model.eval()
    memberships = snapshot.user_memberships.to_dense().numpy()
    users = snapshot.user_ids
    past_times = {uid: [] for uid in users}
    for event in events:
        if event["time"] < cutoff:
            past_times[event["user"]].append((event["time"] - cutoff) / args.step_hours)
    adjacency = (observed_adjacency(users, visible_edges(events, cutoff))
                 if args.topology == "observed" else None)
    config = SimulationConfig(n_users=len(users), steps=args.steps, R=args.bots, L=args.contacts,
                              theta=args.theta, t0=args.entry, seed=args.seed,
                              topology="BA" if args.topology == "observed" else args.topology,
                              strategy=args.strategy, human_interaction=not args.no_human,
                              bot_interaction=not args.no_bot, update_relations=not args.fixed_network)
    readout = make_neural_readout(model.encoder, snapshot, propagation_weights=model.transitions,
                                  freeze_relations=args.fixed_network)
    result = run_simulation(config, adjacency=adjacency, memberships=memberships,
                            event_times=[past_times[uid] for uid in users], readout=readout)
    # An interpretable separate diagnostic from the same user trajectory.
    discussion_weights = memberships / memberships.sum(axis=0, keepdims=True)
    mean_path = (result.opinions @ discussion_weights).mean(axis=1)
    params = asdict(config)
    params["topology"] = args.topology
    return {"platform": data["platform"], "features": snapshot.diagnostics,
            "embedding_source": feature_source, "embedding_dim": dim, "encoder_id": encoder_id,
            "snapshot": {"users": len(users), "texts": len(snapshot.text_ids),
                         "discussions": len(snapshot.thread_ids)},
            "parameters": params, "hours_per_step": args.step_hours,
            "model_weights": weight_source, "simulation": result.metadata,
            "neural_consensus": result.consensus.tolist(),
            "diagnostic_stance_metrics": scenario_metrics([mean_path], [result.opinions],
                                                         entry=config.t0, reference=config.bot_stance),
            "equal_discussion_mean_of_simulated_stances": mean_path.tolist(),
            "scheduled_contacts": result.contacts.sum(axis=1).tolist(),
            "contacts_included_in_update": result.triggered.sum(axis=1).tolist()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--bert-dir", type=Path, help="Local BERT model/tokenizer directory for private text input")
    p.add_argument("--checkpoint", type=Path, help="Optional compatible train.py checkpoint")
    p.add_argument("--cutoff", type=float, help="Exclusive prefix boundary in hours")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--step-hours", type=float, default=1)
    p.add_argument("--bots", type=int, default=1)
    p.add_argument("--contacts", type=int, default=2)
    p.add_argument("--theta", type=float, default=0.20)
    p.add_argument("--entry", type=int, default=0)
    p.add_argument("--topology", choices=("observed", "BA", "WS"), default="observed")
    p.add_argument("--strategy", choices=("random", "degree"), default="random")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--no-human", action="store_true")
    p.add_argument("--no-bot", action="store_true")
    p.add_argument("--fixed-network", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    try:
        output = json.dumps(run(args), indent=2, allow_nan=False)
    except (ValueError, OSError) as exc:
        p.exit(2, f"{exc}\n")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)
