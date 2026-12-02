# Link Prediction Three Ways on ogbl-collab

Team 8, Data and Knowledge Representation. We use the [official OGB temporal split](https://ogb.stanford.edu/docs/linkprop/) to compare common-neighbor heuristics, node2vec, GraphSAGE and a features-only baseline. The main analysis examines which 2019 collaborations Adamic–Adar and GraphSAGE each find at their own global negative cutoff.

## Reproduce the locked experiment

Install GNU Make and [uv](https://docs.astral.sh/uv/). On Linux x86-64 with a compatible NVIDIA driver, run this from the repository root:

```sh
make final DEVICE=cuda
```

The command installs Python 3.11.14 and the pinned dependencies, runs the test suite, downloads ogbl-collab if needed, tunes the three learned methods, runs ten fresh seeds per method, and builds the metrics and bucket reports. Use `DEVICE=cpu` for macOS or a CPU machine. `DEVICE=auto` chooses CUDA when available and otherwise uses CPU for this experiment. Keep the output directory to resume with the same command. Use `FINAL_DIR=runs/new-name` for a new plan or device. The OGB cache defaults to `data/`; set `COLLAB_DATA` to an existing writable dataset cache to reuse it.

The full benchmark is compute-intensive. The archived T4 GraphSAGE run took about 48 minutes at a 400-epoch budget. An archived sparse CPU GraphSAGE run measured 102.9 seconds per epoch and took over 10 hours. The full protocol includes 27 validation trials and 30 fresh fits plus node2vec skip-gram pretraining. Use a persistent disk for checkpoints. Package version pins and seeds help reproduce the experiment, while scores can differ across devices and kernels.

### Stages and artifacts

| Stage | What it produces |
| --- | --- |
| Plan | `runs/final/results/plan.json` contains source and data hashes, device, model settings and the complete candidate lists |
| Tuning | `runs/final/checkpoints/tune/` contains validation-only trial checkpoints and metrics |
| Lock | `runs/final/results/selection.json` records all trials and all three winners before the runner opens the test split |
| Fresh fits | `runs/final/checkpoints/final/` contains separate checkpoints for seeds 0–9 |
| Scoring | `runs/final/scores/` contains float32 arrays in official pair order and exact bucket and overlap row indices |
| Summary | `runs/final/results/final_summary.json`, method JSONL files, and `buckets*/` reports contain Hits@20/50/100, sample standard deviations across seeds, thresholds, bucket coverage and hit intersections |

For a managed runtime with a preinstalled matching environment, use `make check PY=/path/to/python`; run the same pipeline with `make final DEVICE=cuda PY=/path/to/python SKIP_ENV=1`. To stop after validation selection, use `make env` followed by `make final-tune DEVICE=cuda`. You can limit that command to one learned model with `TUNE_METHOD=mlp`, `node2vec`, or `sage`. Use the same device, thread count and output directory for later stages. The runner prevents simultaneous writers to the same checkpoint directory.

## Evaluation protocol

- **Time and graph inputs.** Train on official collaboration records through 2017, tune on 2018 and test on 2019. The loader retains official edge, year and paper-count tensors. The common binary graph is an explicit **topology-only ablation**. It collapses 1,179,052 training records to 967,632 unique undirected pairs. The deterministic weighted CN and AA checks use the sum of official paper counts per pair over permitted years. Weighted CN sums products of the two incident paper-count weights over shared neighbors. Weighted AA further divides each product by the log of the shared neighbor’s weighted degree, with zero contribution at strength at most one.
- **Methods.** CN counts common neighbors, AA discounts hubs, and CN+AA ranks lexicographically by the two scores. node2vec uses ten walks of length 40 per author per skip-gram epoch, context size 10, and frozen 128-dimensional embeddings. GraphSAGE uses three mean-aggregation layers with 256 hidden units and author text. The features-only MLP uses the supplied text vectors. All learned methods use a three-layer Hadamard-product decoder with BCE, uniform endpoint sampling and a 400-epoch cap. GraphSAGE clips gradient norms at 1.
- **System-level comparison.** node2vec and GraphSAGE differ in both representation mechanism and access to author text. The features-only MLP gives a separate text baseline.
- **Equal tuning budget.** Each learned method has nine candidate configurations at seed 0. The MLP crosses learning rates `{0.003, 0.01, 0.03}` with patience `{15, 30, 60}`; GraphSAGE crosses `{0.0003, 0.001, 0.003}` with the same patience values. node2vec covers all nine `p,q` pairs from `{0.5, 1, 2}²` with balanced patience values and skip-gram budgets of 2, 3 and 4 epochs. Each grid row and column contains all three patience values and all three skip-gram budgets. Both learning rates are fixed at 0.01. The earliest maximum validation Hits@50 chooses the checkpoint, and grid order handles configuration ties. The budget counts trials, so wall time can differ.
- **Final evaluation.** After all choices lock, train new models for seeds 0–9. The official evaluator counts a positive only when its score is strictly above the corresponding K-th highest negative. In the secondary test, CN, AA and GraphSAGE score the same pairs using the graph with 2018 edges added. GraphSAGE reuses the weights. Bucket membership always uses the original training graph. The reports show whether GraphSAGE falls inside the historical ±2 point reference bands.
- **Score files.** `{method}_seed{k}_{split}.npy`, where the split is `valid_pos`, `valid_neg`, `test_pos` or `test_neg`. Validation-as-input methods emit only test scores.

## Evidence available now

The learned scores below are **exploratory**. They come from one local seed per method with stored pair-level scores. An earlier GraphSAGE reproduction also changed patience after viewing a test result. The public 2019 pool has already been explored. The fresh evaluation uses new fits with choices based on 2018.

| Method | 2018 Hits@50 | 2019 Hits@50 | 2019 with 2018 edges |
| --- | ---: | ---: | ---: |
| Common neighbors | 52.36% | 41.70% | 52.82% |
| Adamic–Adar | 63.01% | 52.40% | 63.06% |
| CN + AA | 63.01% | 52.40% | — |
| Weighted CN | 60.36% | 50.06% | 61.88% |
| Weighted AA | 63.49% | 53.00% | 64.35% |
| Features-only MLP | 16.67% | 12.62% | — |
| node2vec | 59.15% | 49.21% | — |
| GraphSAGE | 55.28% | 46.91% | 53.04% |

Binary AA alone hits 5,418 test positives that local GraphSAGE misses. GraphSAGE alone hits 2,873, of which 2,559 have zero common neighbors. See the [archived bucket report](results/buckets/summary.md), [2018-graph bucket report](results/buckets_valinput/summary.md), and [weighted-score audit](results/edge_weight_audit.json). The archived tables and audit hashes are tracked. The raw local reproduction scores for these bucket tables are absent from this checkout. The locked ten-seed test and its overlap results are pending.

| Role | Audited status |
| --- | --- |
| 1 · Data, heuristics and analysis | Official splits, metadata, sparse heuristics, tie-break, three bucket partitions and AA/SAGE intersections verified. Final across-seed analysis depends on the locked scores. |
| 2 · Shared decoder, node2vec and MLP | Shared training, frozen representations, validation-only search, logged plans, checkpoints and one-command runner implemented. Full learned sweep pending. |
| 3 · GraphSAGE | Three-layer model, checkpoint resume, T4 timing and both exploratory reproduction bands verified. Locked tuning and ten fresh seeds pending. |

### Quick checks and report

```sh
make env
make check
make report
```

`make report` compiles the six-page NeurIPS-style course report using [Tectonic](https://tectonic-typesetting.github.io/). The [LaTeX source](output/tex/team8_report.tex) uses the [official 2026 style](output/tex/TEMPLATE.md). The [defense transcript](docs/defense-transcript.md) is timed to the course’s six-minute limit. Historical commands and setup notes live in [the midway check](docs/midway.md), [local training](docs/local-training.md), and [the GraphSAGE reproduction](docs/local-sage.md).

**Team:** Alena Petrenko, Irina Napalkova and Ekaterina Salazkina.
