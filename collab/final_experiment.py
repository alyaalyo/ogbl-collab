"""Validation-locked ogbl-collab experiment. Run in an isolated output directory."""
import argparse
import hashlib
import itertools
import json
import os
import statistics
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from . import buckets, heuristics
from .data import load_collab
from .decoder import FrozenEncoder, LinkDecoder, TrainConfig, train_link_predictor
from .evaluate import evaluate_scores, load_scores, save_scores
from .node2vec import train_node2vec
from .sage import SAGEEncoder, score_with_graph
from .sage_local import sparse_graph
from .utils import CKPT_DIR, RESULTS_DIR, SCORES_DIR, get_device, set_seed

METHODS = ("mlp", "node2vec", "sage")
PATIENCES = (15, 30, 60)
WALK_EPOCHS = (2, 3, 4)
SEEDS = tuple(range(10))
TUNE_SEED = 0
CAP = 400
VALID = ("valid_pos", "valid_neg")
TEST = ("test_pos", "test_neg")


def candidates(method):
    if method == "node2vec":
        # Each p, q and patience is paired once with each skip-gram budget.
        return [dict(p=p, q=q, lr=.01, patience=PATIENCES[(i + j) % 3],
                     epochs=WALK_EPOCHS[(i + 2 * j) % 3])
                for i, p in enumerate((.5, 1., 2.)) for j, q in enumerate((.5, 1., 2.))]
    rates = (.003, .01, .03) if method == "mlp" else (.0003, .001, .003)
    return [dict(lr=lr, patience=patience)
            for lr, patience in itertools.product(rates, PATIENCES)]


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def array_digest(values):
    return hashlib.sha256(values.contiguous().numpy().tobytes()).hexdigest()


def make_plan(data, device, threads):
    sources = ("data", "decoder", "node2vec", "sage", "sage_local", "evaluate", "utils",
               "heuristics", "buckets", "final_experiment")
    return dict(
        source_sha256={module: hashlib.sha256(Path(__file__).with_name(f"{module}.py").read_bytes()).hexdigest()
                       for module in sources},
        protocol="topology-only-ablation-v1", device=str(device), torch=torch.__version__,
        threads=threads, seeds=list(SEEDS), tuning_seed=TUNE_SEED, epoch_cap=CAP,
        decoder=dict(hidden=256, layers=3, dropout=0, batch_size=65536),
        node2vec=dict(dim=128, walk_length=40, context_size=10, walks_per_node=10,
                      batch_nodes=256, lr=.01),
        sage=dict(hidden=256, layers=3, dropout=0, grad_clip=1.),
        validation_only=True, selection="max validation Hits@50, ties by candidate order",
        candidates={method: candidates(method) for method in METHODS},
        input_sha256={key: array_digest(value) for key, value in {
            "unique_train_pairs": data.train_pos, "features": data.x, **data.eval_pairs,
            **{f"{part}_{key}": records[key]
               for part, records in (("train", data.train_records), ("valid", data.valid_records))
               for key in ("year", "weight", "edge")},
        }.items()},
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def graph(data, device, with_valid=False):
    edges = data.edge_index_val if with_valid else data.edge_index
    return sparse_graph(edges, data.num_nodes) if device.type == "cpu" else edges


def modules(method, data, config, seed, device, folder, plan):
    set_seed(seed)
    if method == "mlp":
        encoder = FrozenEncoder(data.x)
    elif method == "sage":
        encoder = SAGEEncoder(data.x, graph(data, device))
    else:
        emb_path = folder / "embedding.pt"
        if emb_path.exists():
            z = torch.load(emb_path, map_location="cpu", weights_only=True)
        else:
            z, _ = train_node2vec(data.edge_index, data.num_nodes, p=config["p"], q=config["q"],
                                  epochs=config["epochs"], seed=seed, device=str(device),
                                  ckpt_path=folder / "walks.pt",
                                  resume=True, ckpt_every=100, **plan["node2vec"])
            pending = emb_path.with_suffix(".tmp")
            torch.save(z, pending)
            pending.replace(emb_path)
            (folder / "walks.pt").unlink(missing_ok=True)
        set_seed(seed)
        encoder = FrozenEncoder(z)
    return encoder, LinkDecoder(256 if method == "sage" else encoder.z.shape[1])


def run_model(method, data, config, seed, device, folder, plan, *, final=False):
    folder.mkdir(parents=True, exist_ok=True)
    record_path = folder / "complete.json"
    if record_path.exists():
        record = read_json(record_path)
        if final:
            for name in (method, "sage_valinput") if method == "sage" else (method,):
                scores = load_scores(name, seed)
                expected = TEST if name.endswith("_valinput") else (*VALID, *TEST)
                if set(scores) != set(expected) or any(
                    scores[key].shape != (len(data.eval_pairs[key]),)
                    or not np.isfinite(scores[key]).all() for key in expected
                ) or evaluate_scores(scores) != record[name]:
                    raise RuntimeError(f"Missing or invalid scores for {name} seed {seed}")
        return record

    print(f"{folder.name}: {method} seed {seed}, {config}", flush=True)
    encoder, decoder = modules(method, data, config, seed, device, folder, plan)
    settings = TrainConfig(
        lr=config["lr"], patience=config["patience"], max_epochs=CAP, device=str(device),
        ckpt_path=str(folder / "model.pt"), grad_clip=1. if method == "sage" else None,
        eval_batch_size=32768, validation_only=not final, log_every=5,
    )
    result = train_link_predictor(encoder, decoder, data.train_pos, data.num_nodes,
                                  data.eval_pairs, settings)
    record = dict(seed=seed, config=config, best_epoch=result.best_epoch,
                  epochs_run=result.epochs_run, seconds_per_epoch=result.seconds_per_epoch,
                  total_seconds=result.total_seconds)
    if final:
        save_scores(method, seed, result.scores)
        record[method] = dict(valid=result.valid, test=result.test)
        if method == "sage":
            scores = score_with_graph(encoder, decoder, graph(data, device, with_valid=True),
                                      data.eval_pairs, TEST, batch_size=32768)
            save_scores("sage_valinput", seed, scores)
            record["sage_valinput"] = evaluate_scores(scores)
    else:
        record["valid"] = result.valid
    write_json(record_path, record)
    return record


def select(data, device, plan, requested):
    for method in requested:
        for index, config in enumerate(plan["candidates"][method]):
            run_model(method, data, config, TUNE_SEED, device,
                      CKPT_DIR / "tune" / method / f"candidate-{index}", plan)

    records = {method: [CKPT_DIR / "tune" / method / f"candidate-{index}" / "complete.json"
                        for index in range(len(plan["candidates"][method]))] for method in METHODS}
    if not all(path.exists() for paths in records.values() for path in paths):
        return None
    trials = {method: [read_json(path) for path in paths] for method, paths in records.items()}
    chosen = {method: max(rows, key=lambda row: row["valid"]["hits@50"])["config"]
              for method, rows in trials.items()}
    return dict(plan=plan, chosen=chosen, tuning=trials)


def publish(method, row):
    path = RESULTS_DIR / f"{method}.jsonl"
    records = {r["seed"]: r for line in path.read_text().splitlines() if line.strip()
               for r in [json.loads(line)]} if path.exists() else {}
    records[row["seed"]] = row
    pending = path.with_suffix(".tmp")
    pending.write_text("".join(json.dumps(records[seed]) + "\n" for seed in sorted(records)))
    pending.replace(path)


def summarize():
    items = {}
    references = {"sage": 48.10, "sage_valinput": 54.63}
    for path in sorted(RESULTS_DIR.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        summary = {}
        for split in ("valid", "test"):
            if split not in rows[0]:
                continue
            summary[split] = {}
            for k in ("hits@20", "hits@50", "hits@100"):
                values = [100 * row[split][k] for row in rows]
                summary[split][k] = dict(mean=statistics.mean(values),
                                         std=statistics.stdev(values) if len(values) > 1 else None)
        if path.stem in references:
            reference = references[path.stem]
            summary["reference_check"] = dict(ogb=reference, tolerance_pp=2.,
                                              within_band=abs(summary["test"]["hits@50"]["mean"]
                                                              - reference) <= 2.)
        items[path.stem] = dict(seeds=len(rows), **summary)
    write_json(RESULTS_DIR / "final_summary.json", items)


def final(data, device, lock):
    for method in METHODS:
        for seed in SEEDS:
            record = run_model(method, data, lock["chosen"][method], seed, device,
                               CKPT_DIR / "final" / method / f"seed-{seed}", lock["plan"], final=True)
            names = (method, "sage_valinput") if method == "sage" else (method,)
            for name in names:
                common = {key: record[key] for key in ("seed", "config", "best_epoch", "epochs_run",
                                                        "seconds_per_epoch", "total_seconds")}
                publish(name, dict(method=name, **common, **record[name]))
    for args in (["--tie_break", "--weighted"], ["--valinput", "--weighted"]):
        heuristics.main(args + ["--replace"])
    buckets.main(["--report-any-sage-score"])
    buckets.main(["--report-any-sage-score", "--valinput"])
    summarize()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tune-only", choices=(*METHODS, "all"))
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not all(os.environ.get(key) for key in
               ("COLLAB_RESULTS", "COLLAB_SCORES", "COLLAB_CKPT")):
        parser.error("Use make final or set isolated COLLAB_RESULTS, COLLAB_SCORES and COLLAB_CKPT.")
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    if args.device == "auto" and device.type == "mps":
        device = torch.device("cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(CKPT_DIR / "experiment.lock", timeout=0):
        tune_data = load_collab(include_test=False)
        plan = make_plan(tune_data, device, args.threads)
        plan_path = RESULTS_DIR / "plan.json"
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise RuntimeError("Run plan changed. Use a new FINAL_DIR.")
        else:
            if CKPT_DIR.joinpath("tune").exists() or any(SCORES_DIR.glob("*.npy")) or any(RESULTS_DIR.glob("*.jsonl")):
                raise RuntimeError("Run directories contain untracked outputs. Use a new FINAL_DIR.")
            write_json(plan_path, plan)
        lock_path = RESULTS_DIR / "selection.json"
        if lock_path.exists():
            lock = read_json(lock_path)
            if lock["plan"] != plan:
                raise RuntimeError("Locked selection does not match the run plan.")
        else:
            requested = (args.tune_only,) if args.tune_only in METHODS else METHODS
            lock = select(tune_data, device, plan, requested)
            if lock is not None:
                write_json(lock_path, lock)
        del tune_data
        if not args.tune_only:
            final(load_collab(), device, lock)


if __name__ == "__main__":
    main()
