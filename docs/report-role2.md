# Role 2 report text: dataset, setup, MLP and node2vec

Status: methods/setup text is ready for integration; final multi-seed results
remain pending. The preliminary numbers below must not be presented as final
ten-seed means or compared as if they had estimated uncertainty.

## Dataset and evaluation setup

We use the official temporal split of ogbl-collab, with 235,868 author nodes and
128-dimensional text features. The 1,179,052 training collaboration records up
to 2017 are reduced to 967,632 unique, unweighted, undirected edges. Validation
uses 60,084 positive pairs from 2018; test uses 46,329 positives from 2019. Each
evaluation split has 100,000 fixed negative pairs, preserved in official order.

Hits@50 is the fraction of positive scores strictly above the 50th-highest
negative score under the official OGB evaluator. Hits@20 and Hits@100 are also
reported. Hyperparameters and selected epochs use validation Hits@50. The
final selected configurations are evaluated on seeds 0-9, with mean and sample
standard deviation across seed-level metrics. Tuning itself neither receives
test pairs nor scores test. Earlier exploratory seed-0 test results were already
observed and are disclosed separately; they are not included in the final series.

## Shared decoder and text baseline

Every learned method uses a three-linear-layer decoder with hidden size 256,
ReLU activations and a scalar logit applied to the elementwise product of node
vectors. Training minimizes binary cross-entropy for positive training pairs
and an equal number of uniformly sampled node pairs. Negatives are not filtered
against known edges. Positive batch size is 65,536; all runs retain a 400-epoch
cap and select weights by validation Hits@50.

The features-only MLP applies this decoder directly to the original feature
products, without an additional trainable node encoder or graph input. On seed
0 we compare learning rates 0.001/0.01, dropout 0/0.3 and patience 20/50. This
tests the midway concern about early stopping while keeping architecture and
epoch cap fixed. The selected settings are recorded before final test export.

## Node2vec

Node2vec learns a free 128-dimensional vector per author using ten walks of
length 40, context size 10 and skip-gram negative sampling. It does not
concatenate text features. Its vectors are frozen before training the shared
decoder. The implementation uses a vectorized biased walker and dense Adam
with learning rate 0.01 for embeddings. This differs from sparse-optimizer
recipes and from leaderboard variants that concatenate text features.

We first select 1, 3 or 5 embedding epochs at p=q=1 using validation Hits@50
with decoder lr=0.01, dropout=0 and patience=20. At that budget, all nine
p,q combinations from {0.5,1,2} are compared, together with decoder lr in
{0.001,0.01}. This staged search is not a full joint grid. The winning settings
are fixed for ten seeds. Node2vec is excluded from the secondary valinput
experiment because updating its input graph would require retraining.

## Preliminary local evidence, separate from the final study

| Method, seed 0 | Validation Hits@50 (%) | Test Hits@50 (%) | Setting |
|---|---:|---:|---|
| MLP local | 16.67 | 12.62 | lr=0.01, dropout=0, patience=20 |
| Node2vec local | 59.15 | 49.21 | p=q=1, 3 embedding epochs, decoder lr=0.01, patience=20 |

These completed runs supplied the initial bucket analysis. They establish that
graph-based embeddings outperform the text-only baseline in those runs, but
do not quantify variance or establish the final selected configuration. The
final ten-seed results and corresponding validation/test gaps will be added
after the new experiments and artifact audit finish.

## Reproducibility and limits

The current execution uses Python 3.11, PyTorch 2.5.1, PyG 2.6.1, OGB 1.3.6
and the repository's pinned dependency lock on a Windows CPU with two Torch
threads. Evaluation batches of 32,768 reduce memory use. Checkpoints preserve
optimizer and RNG state; embeddings and trial weights are cached with hashes.
The one-command pipeline applies selected settings to final runs automatically.

A fresh environment installation was checked on the same Windows host. The
planned full run on a different machine remains outstanding. GraphSAGE's
separate patience-50 decision and the earlier exploratory use of test metrics
must remain explicit in the combined limitations section. Additional graph
encoder seeds belong to role 3; this role-2 queue does not produce them.
