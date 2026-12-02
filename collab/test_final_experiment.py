"""Regression checks for the validation/final boundary and locked reruns."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import buckets, final_experiment as experiment, heuristics
from .data import CollabData, _symmetric
from .decoder import FrozenEncoder, LinkDecoder, TrainConfig, train_link_predictor
from .evaluate import load_scores as read, save_scores as save


class FinalExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        u = torch.arange(24)
        edges = torch.stack([u, (u + 1) % len(u)], dim=1)
        self.data = CollabData(
            len(u), torch.randn(len(u), 3), edges, _symmetric(edges), _symmetric(edges),
            {"valid_pos": edges[:10], "valid_neg": torch.randint(len(u), (110, 2)),
             "test_pos": edges[10:], "test_neg": torch.randint(len(u), (110, 2))},
            {"edge": edges, "weight": torch.ones(len(u)), "year": torch.full_like(u, 2017)},
            {"edge": edges[:10], "weight": torch.ones(10), "year": torch.full((10,), 2018)},
        )

    def test_validation_training_never_scores_test_pairs(self):
        class ValidationPairs(dict):
            def __getitem__(self, split):
                if split.startswith("test_"):
                    raise AssertionError("Training touched a test split being hidden")
                return super().__getitem__(split)

        data = self.data
        result = train_link_predictor(
            FrozenEncoder(data.x), LinkDecoder(3, 8), data.train_pos, data.num_nodes,
            ValidationPairs(data.eval_pairs), TrainConfig(max_epochs=1, validation_only=True),
            log=lambda _: None,
        )
        self.assertEqual(set(result.scores), set(experiment.VALID))
        self.assertEqual(result.test, {})

    def test_equal_budgets_and_balanced_node2vec_grid(self):
        for method in experiment.METHODS:
            rows = experiment.candidates(method)
            self.assertEqual(len(rows), 9)
            for patience in experiment.PATIENCES:
                self.assertEqual(sum(row["patience"] == patience for row in rows), 3)
        rows = experiment.candidates("node2vec")
        self.assertEqual(len({(row["p"], row["q"]) for row in rows}), 9)
        self.assertEqual(len({(row["patience"], row["epochs"]) for row in rows}), 9)

    def test_lock_then_score_and_resume(self):
        original_plan = experiment.make_plan

        def toy_plan(data, device, threads):
            result = original_plan(data, device, threads)
            result["node2vec"].update(dim=8, walk_length=5, context_size=3,
                                      walks_per_node=2, batch_nodes=24)
            return result

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoints, scores, results = (root / part for part in ("checkpoints", "scores", "results"))

            def load(*, include_test=True):
                if include_test:
                    self.assertTrue((results / "selection.json").exists())
                    return self.data
                pairs = {key: self.data.eval_pairs[key] for key in experiment.VALID}
                return CollabData(**{**vars(self.data), "eval_pairs": pairs})

            def bucket_main(args):
                argv = args + ["--results_dir", str(results), "--scores_dir", str(scores)]
                return original_bucket_main(argv)

            original_bucket_main = buckets.main
            with (patch.dict("os.environ", {"COLLAB_CKPT": str(checkpoints),
                                            "COLLAB_SCORES": str(scores), "COLLAB_RESULTS": str(results)}),
                  patch.object(experiment, "CAP", 2), patch.object(experiment, "SEEDS", (0, 1)),
                  patch.object(experiment, "CKPT_DIR", checkpoints), patch.object(experiment, "SCORES_DIR", scores),
                  patch.object(experiment, "RESULTS_DIR", results), patch.object(heuristics, "RESULTS_DIR", results),
                  patch.object(experiment, "load_collab", side_effect=load),
                  patch.object(buckets, "load_collab", side_effect=load),
                  patch.object(heuristics, "load_collab", side_effect=load),
                  patch.object(buckets, "main", side_effect=bucket_main),
                  patch.object(experiment, "make_plan", side_effect=toy_plan),
                  patch.object(experiment, "candidates", side_effect=lambda _: [{"lr": .01, "patience": 1,
                                                                                "p": 1., "q": 1., "epochs": 1}]),
                  patch.object(experiment, "save_scores", wraps=lambda m, s, v: save(m, s, v, scores)),
                  patch.object(experiment, "load_scores", wraps=lambda m, s: read(m, s, scores)),
                  patch.object(heuristics, "save_scores", wraps=lambda m, s, v: save(m, s, v, scores))):
                experiment.main(["--device", "cpu", "--tune-only", "mlp"])
                self.assertFalse((results / "selection.json").exists())
                self.assertFalse(scores.exists())
                experiment.main(["--device", "cpu"])
                summary = experiment.read_json(results / "final_summary.json")
                self.assertEqual(summary["sage"]["seeds"], 2)
                self.assertEqual(summary["aa"]["seeds"], 1)
                self.assertTrue((results / "buckets" / "overlaps.csv").exists())
                experiment.main(["--device", "cpu"])
                self.assertEqual(experiment.read_json(results / "final_summary.json"), summary)
