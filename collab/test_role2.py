"""Tuning must not inspect test; final export and pause/resume must preserve artifacts."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .decoder import FrozenEncoder, LinkDecoder, TrainConfig, TrainingPaused, train_link_predictor
from .evaluate import load_scores
from .node2vec import train_node2vec
from .role2 import Experiment, configuration, select


def toy():
    torch.manual_seed(42)
    n = 20
    nodes = torch.arange(n)
    edges = torch.stack([nodes, (nodes + 1) % n])
    return SimpleNamespace(num_nodes=n, x=torch.randn(n, 4), edge_index=edges, train_pos=edges.t(),
        eval_pairs={"valid_pos": edges.t()[:5], "test_pos": edges.t()[5:10],
                    "valid_neg": torch.randint(0, n, (100, 2)), "test_neg": torch.randint(0, n, (100, 2))})


class Role2Tests(unittest.TestCase):
    def test_validation_only_never_visits_poisoned_test_pairs(self):
        data = toy()
        data.eval_pairs["test_pos"] = data.eval_pairs["test_neg"] = None
        cfg = TrainConfig(max_epochs=2, score_test=False, batch_size=10)
        result = train_link_predictor(FrozenEncoder(data.x), LinkDecoder(4, 8), data.train_pos,
                                      data.num_nodes, data.eval_pairs, cfg, log=lambda m: None)
        self.assertEqual(result.test, {})
        self.assertEqual(set(result.scores), {"valid_pos", "valid_neg"})

    def test_selection_uses_validation_and_rejects_test_records(self):
        a, b = dict(valid={"hits@50": .2}, trial="a"), dict(valid={"hits@50": .3}, trial="b")
        self.assertEqual(select([a, b])["trial"], "b")
        self.assertEqual(select([b, dict(b, trial="tie")])["trial"], "b")
        with self.assertRaises(ValueError):
            select([dict(a, test={"hits@50": 1.0})])
        with self.assertRaises(ValueError):
            select([dict(valid={"hits@50": float("nan")})])

    def test_trial_export_and_completed_final_reuse(self):
        data = toy()
        config = dict(configuration("mlp"), max_epochs=2, hidden=8, batch_size=10, eval_batch_size=32)
        with tempfile.TemporaryDirectory() as root:
            experiment = Experiment(data, root)
            with patch("collab.role2.train_link_predictor", wraps=train_link_predictor) as train:
                trial = experiment.trial(config)
                self.assertEqual(set(train.call_args.args[4]), {"valid_pos", "valid_neg"})
                self.assertFalse(train.call_args.args[5].score_test)
            self.assertNotIn("test", trial)
            with patch("collab.role2.train_link_predictor", side_effect=AssertionError("No retraining expected")):
                record = experiment.export_final(config)
                again = experiment.export_final(config)
            self.assertEqual(record, again)
            self.assertEqual(record["valid"], trial["valid"])
            self.assertEqual(len(load_scores("mlp_final", 0, Path(root) / "scores")), 4)
            self.assertEqual(len((Path(root) / "results/mlp_final.jsonl").read_text().splitlines()), 1)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                experiment.export_final(dict(config, lr=.123))
            data.x[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "differs"):
                Experiment(data, root)

    def test_decoder_pause_writes_resumable_checkpoint(self):
        data = toy()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            flag, checkpoint = root / "pause", root / "decoder.pt"
            flag.touch()
            cfg = TrainConfig(max_epochs=2, batch_size=10, score_test=False, ckpt_every=1,
                              ckpt_path=str(checkpoint), pause_file=str(flag))
            with self.assertRaises(TrainingPaused):
                train_link_predictor(FrozenEncoder(data.x), LinkDecoder(4, 8), data.train_pos,
                                     data.num_nodes, data.eval_pairs, cfg, log=lambda m: None)
            self.assertEqual(torch.load(checkpoint, weights_only=False)["epoch"], 1)
            flag.unlink()
            result = train_link_predictor(FrozenEncoder(data.x), LinkDecoder(4, 8), data.train_pos,
                                          data.num_nodes, data.eval_pairs, cfg, log=lambda m: None)
            self.assertEqual(result.epochs_run, 2)
            self.assertEqual(len(result.history), 2)

    def test_failed_checkpoint_write_preserves_previous_epoch(self):
        data = toy()
        with tempfile.TemporaryDirectory() as root:
            checkpoint = Path(root) / "decoder.pt"
            cfg = TrainConfig(max_epochs=1, score_test=False, ckpt_every=1, ckpt_path=str(checkpoint))
            train_link_predictor(FrozenEncoder(data.x), LinkDecoder(4, 8), data.train_pos,
                                 data.num_nodes, data.eval_pairs, cfg, log=lambda m: None)

            def fail_save(value, path):
                Path(path).write_bytes(b"incomplete")
                raise OSError("simulated interrupted write")

            with patch("collab.decoder.torch.save", side_effect=fail_save), self.assertRaises(OSError):
                train_link_predictor(FrozenEncoder(data.x), LinkDecoder(4, 8), data.train_pos,
                                     data.num_nodes, data.eval_pairs, replace(cfg, max_epochs=2), log=lambda m: None)
            self.assertEqual(torch.load(checkpoint, weights_only=False)["epoch"], 1)

    def test_embedding_pause_resumes_exactly(self):
        data = toy()
        kwargs = dict(dim=4, walk_length=5, context_size=3, walks_per_node=2, epochs=2,
                      batch_nodes=4, ckpt_every=1, seed=3, log=lambda m: None)
        expected, _ = train_node2vec(data.edge_index, data.num_nodes, **kwargs)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            flag = root / "pause"
            flag.touch()
            with self.assertRaises(TrainingPaused):
                train_node2vec(data.edge_index, data.num_nodes, **kwargs, ckpt_path=root / "n2v.pt", pause_file=flag)
            flag.unlink()
            actual, _ = train_node2vec(data.edge_index, data.num_nodes, **kwargs,
                                       ckpt_path=root / "n2v.pt", pause_file=flag, resume=True)
            self.assertTrue(torch.equal(actual, expected))

    def test_selected_grid_winners_drive_all_twenty_final_runs(self):
        with tempfile.TemporaryDirectory() as root:
            experiment = Experiment(toy(), root)
            seen = []

            def trial(config):
                seen.append(config)
                if config["family"] == "mlp":
                    value = .5 + .1 * (config["lr"] == .001) + .02 * (config["dropout"] == .3) + .01 * (config["patience"] == 50)
                else:
                    value = (.6 if config["n2v_epochs"] == 3 else .2) + .1 * (config["p"] == 2) + .1 * (config["q"] == .5) + .05 * (config["lr"] == .001)
                return dict(trial=str(len(seen)), config=config, valid={"hits@50": value})

            with patch.object(experiment, "trial", side_effect=trial):
                mlp = experiment.tune_mlp()
                node = experiment.tune_node2vec()
            self.assertEqual(len(seen), 8 + 3 + 18)
            grid = seen[11:]
            self.assertEqual(len({(c["p"], c["q"]) for c in grid}), 9)
            self.assertEqual({c["n2v_epochs"] for c in grid}, {3})
            self.assertEqual((mlp["lr"], mlp["dropout"], mlp["patience"]), (.001, .3, 50))
            self.assertEqual((node["p"], node["q"], node["lr"]), (2, .5, .001))
            with patch.object(experiment, "export_final") as export, patch("collab.role2.subprocess.run"):
                experiment.final()
            configs = [call.args[0] for call in export.call_args_list]
            self.assertEqual(configs, [dict(mlp, seed=s) for s in range(10)] + [dict(node, seed=s) for s in range(10)])


if __name__ == "__main__":
    unittest.main()
