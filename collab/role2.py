"""Validation-only tuning and ten-seed role-2 experiments, with resumable CPU jobs.

python -m collab.role2                 # all stages, sequentially
python -m collab.role2 --pause         # request pause at next saved checkpoint
python -m collab.role2 --resume        # continue the same plan after a pause
"""
import argparse
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock
import numpy as np
import torch

from .data import load_collab
from .decoder import FrozenEncoder, LinkDecoder, TrainConfig, TrainingPaused, _score_splits, train_link_predictor
from .evaluate import evaluate_scores, load_scores, save_scores
from .node2vec import train_node2vec
from .reproduce import write_status
from .utils import ROOT, set_seed

PLAN = dict(version=1, device="cpu", threads=2, seeds=list(range(10)),
            mlp_lr=[0.001, 0.01], mlp_dropout=[0.0, 0.3], mlp_patience=[20, 50],
            node2vec_epochs=[1, 3, 5], node2vec_pq=[0.5, 1.0, 2.0],
            node2vec_lr=[0.001, 0.01], node2vec_dropout=0.0, node2vec_patience=20,
            epoch_budget_decoder_lr=0.01, max_epochs=400, hidden=256,
            batch_size=65536, eval_batch_size=32768,
            dim=128, walk_length=40, context_size=10, walks_per_node=10,
            batch_nodes=256, embedding_lr=0.01, selection="validation Hits@50; first candidate wins ties")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def configuration(family, seed=0, lr=.01, dropout=0., patience=20, **embedding):
    return dict(family=family, seed=seed, lr=lr, dropout=dropout, patience=patience,
                max_epochs=PLAN["max_epochs"], hidden=PLAN["hidden"],
                batch_size=PLAN["batch_size"], eval_batch_size=PLAN["eval_batch_size"], **embedding)


def select(records):
    """Input records come only from validation-only trials; deterministic tie order."""
    if not records or any(not np.isfinite(r["valid"]["hits@50"]) for r in records):
        raise ValueError("Selection requires finite validation metrics")
    if any("test" in record for record in records):
        raise ValueError("Tuning records must not contain test metrics")
    return max(records, key=lambda r: r["valid"]["hits@50"])


class Experiment:
    def __init__(self, data, root=ROOT):
        self.data, self.root = data, Path(root)
        self.results = self.root / "results/role2"
        self.checkpoints = self.root / "checkpoints/role2"
        self.embeddings = self.root / "embeddings/role2"
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.status = self.logs / "role2_status.json"
        self.pause_file = self.logs / "role2.pause"
        self.stage = "initializing"
        environment = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "ogb", "torch-geometric")}
        manifest = dict(plan=PLAN, environment=environment, inputs={
            name: hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
            for name, tensor in {"x": data.x, "train": data.edge_index, **data.eval_pairs}.items()})
        manifest_path = self.results / "plan.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("Role-2 plan, input data or environment differs; refusing mixed runs")
        elif any(p.exists() for p in (self.checkpoints, self.embeddings)):
            raise ValueError("Existing role-2 checkpoints have no plan manifest")
        write_json(manifest_path, manifest)
        self.environment = environment

    def progress(self, message):
        print(f"[{self.stage}] {message}", flush=True)
        write_status(self.status, "running", stage=self.stage, progress=message)

    def check_pause(self):
        if self.pause_file.exists():
            raise TrainingPaused("Paused between experiments")

    def vectors(self, config):
        if config["family"] == "mlp":
            return self.data.x, None
        emb_cfg = dict(seed=config["seed"], p=config["p"], q=config["q"], epochs=config["n2v_epochs"],
                       dim=PLAN["dim"], walk_length=PLAN["walk_length"], context_size=PLAN["context_size"],
                       walks_per_node=PLAN["walks_per_node"], batch_nodes=PLAN["batch_nodes"], lr=PLAN["embedding_lr"])
        name = digest(emb_cfg)
        path, meta = self.embeddings / f"{name}.pt", self.embeddings / f"{name}.json"
        if meta.exists():
            record = json.loads(meta.read_text())
            if record["config"] != emb_cfg or not path.exists() or file_hash(path) != record["sha256"]:
                raise ValueError("Cached embeddings are missing or inconsistent")
            return torch.load(path, map_location="cpu", weights_only=True), record
        self.check_pause()
        self.progress(f"Training/resuming embeddings {emb_cfg}")
        z, seconds = train_node2vec(self.data.edge_index, self.data.num_nodes, **emb_cfg, device="cpu",
                                    ckpt_path=self.checkpoints / f"embedding_{name}.pt", resume=True,
                                    ckpt_every=100, pause_file=str(self.pause_file), log=self.progress)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(z, path)
        record = dict(config=emb_cfg, sha256=file_hash(path), seconds=seconds,
                      file=str(path.relative_to(self.root)))
        write_json(meta, record)
        return z, record

    def trial(self, config):
        self.check_pause()
        name = config["family"] + "_" + digest(config)
        record_path = self.results / "trials" / f"{name}.json"
        best_path = self.checkpoints / f"{name}_best.pt"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            if record["config"] != config or not best_path.exists() or file_hash(best_path) != record["weights_sha256"]:
                raise ValueError("Completed trial has missing/inconsistent selected weights")
            return record
        z, embedding = self.vectors(config)
        set_seed(config["seed"])
        encoder, decoder = FrozenEncoder(z), LinkDecoder(z.shape[1], config["hidden"], dropout=config["dropout"])
        self.progress(f"Starting/resuming decoder {config}")
        cfg = TrainConfig(**{key: config[key] for key in ("lr", "patience", "max_epochs", "batch_size", "eval_batch_size")},
                          device="cpu", ckpt_path=str(self.checkpoints / f"{name}.pt"), ckpt_every=1,
                          resume=True, log_every=1, score_test=False, pause_file=str(self.pause_file))
        # Defense in depth: tuning receives no test pairs at all.
        valid_pairs = {k: self.data.eval_pairs[k] for k in ("valid_pos", "valid_neg")}
        result = train_link_predictor(encoder, decoder, self.data.train_pos, self.data.num_nodes,
                                      valid_pairs, cfg, log=self.progress)
        assert not result.test
        best_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(decoder=decoder.state_dict(), config=config, embedding=embedding), best_path)
        write_json(self.logs / "role2" / f"{name}_history.json", result.history)
        record = dict(trial=name, config=config, valid=result.valid, best_epoch=result.best_epoch,
                      epochs_run=result.epochs_run, total_seconds=result.total_seconds,
                      seconds_per_epoch=result.seconds_per_epoch, embedding=embedding,
                      weights_file=str(best_path.relative_to(self.root)), weights_sha256=file_hash(best_path))
        write_json(record_path, record)
        return record

    def choose(self, name, records):
        winner = select(records)
        path = self.results / "selection.json"
        selected = json.loads(path.read_text()) if path.exists() else {}
        selected[name] = dict(trial=winner["trial"], config=winner["config"], valid=winner["valid"],
                              candidates=[dict(trial=r["trial"], valid=r["valid"]) for r in records])
        write_json(path, selected)
        self.progress(f"Selected {name}: {winner['config']}, validation Hits@50={winner['valid']['hits@50']:.6f}")
        return winner["config"]

    def tune_mlp(self):
        self.stage = "mlp_tuning"
        records = [self.trial(configuration("mlp", lr=lr, dropout=dropout, patience=patience))
                   for lr, dropout, patience in itertools.product(PLAN["mlp_lr"], PLAN["mlp_dropout"], PLAN["mlp_patience"])]
        return self.choose("mlp", records)

    def tune_node2vec(self):
        self.stage = "node2vec_epoch_budget"
        candidates = [self.trial(configuration("node2vec", p=1., q=1., n2v_epochs=epochs,
                       lr=PLAN["epoch_budget_decoder_lr"], patience=PLAN["node2vec_patience"]))
                      for epochs in PLAN["node2vec_epochs"]]
        epochs = self.choose("node2vec_epoch_budget", candidates)["n2v_epochs"]
        self.stage = "node2vec_pq_lr_grid"
        records = [self.trial(configuration("node2vec", p=p, q=q, n2v_epochs=epochs,
                                           lr=lr, patience=PLAN["node2vec_patience"]))
                   for p, q, lr in itertools.product(PLAN["node2vec_pq"], PLAN["node2vec_pq"], PLAN["node2vec_lr"])]
        return self.choose("node2vec", records)

    def export_final(self, config):
        """Train on validation only, then score test once for each selected-config seed."""
        method, seed = config["family"] + "_final", config["seed"]
        path = self.root / "results" / f"{method}.jsonl"
        completed = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        for record in completed:
            if record["seed"] == seed:
                scores = load_scores(method, seed, self.root / "scores")
                if record["hparams"] != config or set(scores) != set(self.data.eval_pairs) or any(
                        values.shape != (len(self.data.eval_pairs[split]),) or values.dtype != np.float32
                        or not np.isfinite(values).all() for split, values in scores.items()):
                    raise ValueError("Completed final run has inconsistent configuration/scores")
                if evaluate_scores(scores) != {k: record[k] for k in ("valid", "test")}:
                    raise ValueError("Final score metrics differ from saved result")
                return record
        trial = self.trial(config)
        self.check_pause()
        z, embedding = self.vectors(config)
        saved = torch.load(self.root / trial["weights_file"], map_location="cpu", weights_only=False)
        if saved["config"] != config or saved["embedding"] != embedding:
            raise ValueError("Selected weights do not match the requested final configuration/embeddings")
        decoder = LinkDecoder(z.shape[1], config["hidden"], dropout=config["dropout"])
        decoder.load_state_dict(saved["decoder"])
        scores = _score_splits(FrozenEncoder(z), decoder, self.data.eval_pairs, tuple(self.data.eval_pairs), config["eval_batch_size"])
        metrics = evaluate_scores(scores)
        if metrics["valid"] != trial["valid"]:
            raise ValueError("Exported selected weights do not reproduce validation metrics")
        save_scores(method, seed, scores, self.root / "scores")
        record = dict(timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), method=method, seed=seed, device="cpu",
                      hparams=config, best_epoch=trial["best_epoch"], epochs_run=trial["epochs_run"],
                      total_seconds=trial["total_seconds"], seconds_per_epoch=trial["seconds_per_epoch"],
                      embedding_seconds=embedding["seconds"] if embedding else None,
                      trial=trial["trial"], environment=self.environment, **metrics)
        completed.append(record)
        pending = path.with_name(path.name + ".tmp")
        pending.write_text("".join(json.dumps(r) + "\n" for r in completed), encoding="utf-8")
        pending.replace(path)
        self.progress(f"Saved {method} seed {seed}: validation {metrics['valid']}, test {metrics['test']}")
        return record

    def final(self):
        choices = json.loads((self.results / "selection.json").read_text())
        if not {"mlp", "node2vec", "node2vec_epoch_budget"} <= choices.keys():
            raise ValueError("Complete both tuning stages before final experiments")
        for family in ("mlp", "node2vec"):
            for seed in PLAN["seeds"]:
                self.stage = f"{family}_final_seed{seed}"
                self.check_pause()
                self.export_final(dict(choices[family]["config"], seed=seed))
            subprocess.run([sys.executable, "-m", "collab.summarize"], cwd=self.root, check=True)
            subprocess.run([sys.executable, "-m", "collab.buckets"], cwd=self.root, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "tune", "mlp-tune", "node2vec-tune", "final"), default="all")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--pause", action="store_true")
    controls.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pause_file = logs / "role2.pause"
    if args.pause:
        pause_file.touch()
        print("Pause requested; the job will stop after its next saved checkpoint", flush=True)
        return
    torch.set_num_threads(2)
    with FileLock(str(logs / "role2.lock"), timeout=0):
        if args.resume:
            pause_file.unlink(missing_ok=True)
        experiment = None
        try:
            if pause_file.exists():
                raise TrainingPaused("Use --resume to continue the paused plan")
            write_status(logs / "role2_status.json", "loading", requested_stage=args.stage)
            experiment = Experiment(load_collab())
            if args.stage in ("all", "tune", "mlp-tune"):
                experiment.tune_mlp()
            if args.stage in ("all", "tune", "node2vec-tune"):
                experiment.tune_node2vec()
            if args.stage in ("all", "final"):
                experiment.final()
            write_status(experiment.status, "complete", completed_stage=args.stage,
                         final_seeds=PLAN["seeds"] if args.stage in ("all", "final") else [])
        except TrainingPaused as error:
            write_status(logs / "role2_status.json", "paused", stage=experiment.stage if experiment else args.stage, reason=str(error))
            print(str(error), flush=True)
        except Exception as error:
            write_status(logs / "role2_status.json", "failed", stage=experiment.stage if experiment else args.stage,
                         error=f"{type(error).__name__}: {error}")
            raise


if __name__ == "__main__":
    main()
