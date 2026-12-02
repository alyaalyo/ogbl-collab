"""Audit role-1 evidence, export exact AA/SAGE disagreements and prepare report data.

python -m collab.finalize_role1 --verify-weights
No model training. Rerun collab.buckets for both graph variants before this command.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import buckets
from .data import load_collab
from .decoder import FrozenEncoder, LinkDecoder, _score_splits
from .evaluate import evaluate_scores, load_scores, score_path
from .utils import ROOT, RESULTS_DIR, SCORES_DIR, CKPT_DIR, EMB_DIR


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_rows(actual, expected):
    """Reject stale, duplicated, missing or numerically inconsistent bucket rows."""
    keys = ("method", "seed", "partition", "bucket")
    index = {tuple(str(row[k]) for k in keys): row for row in actual}
    expected_keys = {tuple(str(row[k]) for k in keys) for row in expected}
    if len(index) != len(actual) or len(actual) != len(expected) or set(index) != expected_keys:
        raise ValueError("Duplicated/missing bucket rows")
    for row in expected:
        saved = index[tuple(str(row[k]) for k in keys)]
        for field in ("size", "hits", "share", "hits50", "threshold"):
            if row[field] is None:
                if saved[field] not in (None, ""):
                    raise ValueError("Empty bucket must be N/A")
            elif not np.isclose(float(saved[field]), row[field], rtol=0, atol=1e-12):
                raise ValueError(f"Bucket mismatch: {row['method']} {row['bucket']} {field}")


def verify_local_weights(data, method, seed, scores, record):
    """Optional stronger provenance check for the available local reproductions."""
    base = method.removesuffix("_valinput")
    if base not in ("mlp_local", "node2vec_local", "sage_local"):
        return False
    saved = torch.load(CKPT_DIR / f"{base}_seed{seed}_final.pt", map_location="cpu", weights_only=False)
    if saved["best_epoch"] != record["best_epoch"]:
        raise ValueError("Selected checkpoint epoch differs from metric record")
    if base == "sage_local":
        from .sage_local import build, sparse_graph
        encoder, decoder = build(data)
        encoder.load_state_dict(saved["encoder"])
        if method.endswith("_valinput"):
            encoder.set_graph(sparse_graph(data.edge_index_val, data.num_nodes))
    else:
        z = data.x if base == "mlp_local" else torch.load(
            EMB_DIR / f"node2vec_local_seed{seed}.pt", map_location="cpu", weights_only=True)
        encoder, decoder = FrozenEncoder(z), LinkDecoder(128, 256, dropout=0.)
    decoder.load_state_dict(saved["decoder"])
    actual = _score_splits(encoder, decoder, data.eval_pairs, tuple(scores), 32768)
    for split in scores:
        np.testing.assert_array_equal(actual[split].numpy(), scores[split])
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--mlp", default="mlp_local")
    parser.add_argument("--node2vec", default="node2vec_local")
    parser.add_argument("--sage", default="sage_local")
    parser.add_argument("--sage-valinput", default="sage_local_valinput")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    methods = ["cn", "aa", "cn_aa", args.mlp, args.node2vec, args.sage]
    variants = ["cn_valinput", "aa_valinput", args.sage_valinput]
    data = load_collab()
    labels, metadata = buckets.make_buckets(data.edge_index, data.num_nodes, data.eval_pairs["test_pos"])
    records, discovered = buckets.result_records(RESULTS_DIR), buckets.discover_runs(SCORES_DIR)
    selected, masks, sources, verified = {}, {}, {}, []
    for method in methods + variants:
        seeds = sorted(seed for name, seed in discovered if name == method)
        if not seeds:
            raise ValueError(f"Missing required scores: {method}")
        runs = []
        for seed in seeds:
            record = records[method, seed]
            scores = load_scores(method, seed)
            expected = {"test_pos", "test_neg"} if method.endswith("_valinput") else set(data.eval_pairs)
            if set(scores) != expected:
                raise ValueError(f"Missing/unexpected score splits for {method} seed {seed}")
            for split, values in scores.items():
                if values.dtype != np.float32 or values.shape != (len(data.eval_pairs[split]),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid scores: {method} {split}")
                path = score_path(method, seed, split)
                sources[path.relative_to(ROOT).as_posix()] = sha(path)
            metrics = evaluate_scores(scores)
            for split, values in metrics.items():
                for metric, value in values.items():
                    if not np.isclose(value, record[split][metric], rtol=0, atol=1e-7):
                        raise ValueError(f"Metric mismatch: {method} {split} {metric}")
            masks[method, seed] = buckets.hit_mask(scores["test_pos"], scores["test_neg"])
            if args.verify_weights and verify_local_weights(data, method, seed, scores, record):
                verified.append(dict(method=method, seed=seed))
            runs.append(record)
        parts = ("test",) if method.endswith("_valinput") else ("valid", "test")
        summary = {split: {
            metric: dict(mean=float(np.mean([r[split][metric] for r in runs])),
                         std=float(np.std([r[split][metric] for r in runs], ddof=1)) if len(runs) > 1 else None)
            for metric in ("hits@20", "hits@50", "hits@100")} for split in parts}
        selected[method] = dict(seeds=seeds, runs=runs, metrics=summary)
    for name, canonical in ((args.sage, "sage"), (args.sage_valinput, "sage_valinput")):
        buckets.check_sage_reproduction(canonical, [r["test"]["hits@50"] for r in selected[name]["runs"]])
    if selected[args.sage]["seeds"] != selected[args.sage_valinput]["seeds"]:
        raise ValueError("Graph variants must contain the same GraphSAGE seeds")

    audited = {}
    exports = ROOT / "output/artifacts"
    exports.mkdir(parents=True, exist_ok=True)
    for folder, names, aa, sage in (("buckets", methods, "aa", args.sage),
                                    ("buckets_valinput", variants, "aa_valinput", args.sage_valinput)):
        target = RESULTS_DIR / folder
        manifest = json.loads((target / "manifest.json").read_text())
        for key, tensor in (("train_pairs_sha256", data.train_pos), ("test_pos_sha256", data.eval_pairs["test_pos"]),
                            ("test_neg_sha256", data.eval_pairs["test_neg"])):
            if manifest[key] != buckets.digest(tensor):
                raise ValueError(f"Pair-order mismatch: {folder} {key}")
        for entry in manifest["sources"]:
            if sha(SCORES_DIR / entry["file"]) != entry["sha256"]:
                raise ValueError("Source scores changed after bucket generation")
        with np.load(SCORES_DIR / folder / "test_buckets.npz") as stored:
            for key, values in metadata.items():
                np.testing.assert_array_equal(stored[key], values)
        with (target / "per_seed.csv").open() as stream:
            actual = [r for r in csv.DictReader(stream) if r["method"] in names]
        expected = [row for (method, seed), (hit, threshold) in masks.items() if method in names
                    for row in buckets.bucket_rows(method, seed, labels, hit, threshold)]
        verify_rows(actual, expected)
        intersections = []
        output = exports / f"{folder}_aa_sage_disagreements.csv.gz"
        with gzip.open(output, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "row_index", "u", "v", "aa_hit", "sage_hit", "common_neighbors", "min_degree", "repeat"])
            for seed in selected[sage]["seeds"]:
                left, right = masks[aa, 0][0], masks[sage, seed][0]
                quadrants = buckets.overlap_masks(left, right)
                with np.load(SCORES_DIR / folder / f"{aa}_seed0__{sage}_seed{seed}.npz") as stored:
                    for name, mask in quadrants.items():
                        np.testing.assert_array_equal(stored[name], np.flatnonzero(mask))
                for partition, bucket, mask in buckets.masks(labels):
                    intersections.append(dict(seed=seed, partition=partition, bucket=bucket,
                        **{name: int((value & mask).sum()) for name, value in quadrants.items()}))
                for i in np.flatnonzero(left != right):
                    writer.writerow([seed, int(i), *map(int, metadata["pairs"][i]), int(left[i]), int(right[i]),
                                     int(metadata["common_neighbors"][i]), int(metadata["min_degree"][i]), int(metadata["repeat"][i])])
        audited[folder] = dict(rows=buckets.aggregate(expected), intersections=intersections,
                               disagreement_file=output.relative_to(ROOT).as_posix())
    # Exact lexicographic CN + AA behavior at the global threshold, including ties.
    cn, aa, combined = [load_scores(m, 0) for m in ("cn", "aa", "cn_aa")]
    for split in ("valid", "test"):
        threshold = sorted(zip(cn[f"{split}_neg"], aa[f"{split}_neg"]))[-50]
        expected = (cn[f"{split}_pos"] > threshold[0]) | ((cn[f"{split}_pos"] == threshold[0]) & (aa[f"{split}_pos"] > threshold[1]))
        np.testing.assert_array_equal(expected, buckets.hit_mask(combined[f"{split}_pos"], combined[f"{split}_neg"])[0])
    payload = dict(dataset=dict(nodes=data.num_nodes, train_unique=len(data.train_pos),
                               expanded_edges=data.edge_index_val.shape[1] // 2,
                               split_sizes={k: len(v) for k, v in data.eval_pairs.items()}),
                   methods=methods, variants=variants, models=selected, **audited,
                   score_sha256=sources, weights_verified=verified,
                   checks=["official split sizes, finite float32 values and recorded evaluator metrics",
                           "source hashes and official pair-order manifests",
                           "bucket membership recomputed from training graph for both variants",
                           "all bucket sizes, counts, shares and global thresholds",
                           "exact AA/GraphSAGE intersection indices and disagreement exports",
                           "exact CN/AA lexicographic tie-break masks", "both GraphSAGE reproduction gates"])
    (RESULTS_DIR / "role1_report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Role 1 audit passed: {len(sources)} score files, {len(verified)} selected-weight checks; report data and disagreements exported")


if __name__ == "__main__":
    main()
