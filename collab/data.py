"""Loading ogbl-collab into the tensors every method shares.

Conventions (from the proposal):
  * Official edge/year/weight records are retained for train and validation.
  * The topology-only ablation uses a binary undirected projection of those records.
  * "val as input" variant: A plus the 2018 validation positives.
  * Evaluation pairs are the official OGB ones, in the official order. Score
    files (see evaluate.py) follow this order, so any method's scores can be
    joined row by row with any other method's.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

from .utils import DATA_DIR


@dataclass
class CollabData:
    num_nodes: int
    x: torch.Tensor               # [N, 128] text features
    train_pos: torch.Tensor       # [E_train, 2] unique undirected pairs, u < v (967,632)
    edge_index: torch.Tensor      # [2, 2*E_train] symmetric, from train_pos (input graph A)
    edge_index_val: torch.Tensor  # [2, ...] symmetric, A + 2018 edges ("val as input")
    eval_pairs: dict              # {"valid_pos","valid_neg","test_pos","test_neg"} -> [M, 2]

    train_records: dict | None = None  # official edge, year and weight tensors
    valid_records: dict | None = None


def _unique_undirected(pairs: torch.Tensor) -> torch.Tensor:
    pairs = torch.sort(pairs, dim=1).values
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]  # drop self-loops (none expected)
    return torch.unique(pairs, dim=0)


def _symmetric(pairs: torch.Tensor) -> torch.Tensor:
    return torch.cat([pairs.t(), pairs.flip(1).t()], dim=1)


def load_collab(root=DATA_DIR, *, include_test=True) -> CollabData:
    from ogb.linkproppred import PygLinkPropPredDataset

    dataset = PygLinkPropPredDataset("ogbl-collab", root=str(root))
    graph = dataset[0]
    if include_test:
        split = dataset.get_edge_split()
    else:
        # OGB 1.3.6 get_edge_split() eagerly reads test.pt. Open only train and
        # validation files during selection, using the same OGB conversion.
        from ogb.utils.torch_util import replace_numpy_with_torchtensor

        split_dir = Path(dataset.root) / "split" / dataset.meta_info["split"]
        split = {part: replace_numpy_with_torchtensor(
            torch.load(split_dir / f"{part}.pt", map_location="cpu", weights_only=False))
            for part in ("train", "valid")}

    train_pos = _unique_undirected(split["train"]["edge"])
    with_val = _unique_undirected(torch.cat([train_pos, split["valid"]["edge"]], dim=0))

    eval_pairs = {f"{part}_{kind}": split[part][key]
                  for part in (("valid", "test") if include_test else ("valid",))
                  for kind, key in (("pos", "edge"), ("neg", "edge_neg"))}
    return CollabData(
        num_nodes=graph.num_nodes,
        x=graph.x,
        train_pos=train_pos,
        edge_index=_symmetric(train_pos),
        edge_index_val=_symmetric(with_val),
        eval_pairs=eval_pairs,
        train_records={key: split["train"][key] for key in ("edge", "year", "weight")},
        valid_records={key: split["valid"][key] for key in ("edge", "year", "weight")},
    )
