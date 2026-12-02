# Role 3 report text: GraphSAGE, limitations and risks

Source of all numbers: `results/sage.jsonl` and `results/sage_valinput.jsonl`
(seeds 0-9), the run logs of seeds 1-9, and the merged repository for seed 0.

## GraphSAGE

Among the learned methods, GraphSAGE is the one that uses both the text features
and the graph structure, trained end to end. The encoder has three `SAGEConv`
layers with mean aggregation and 256 units, ReLU between layers and no dropout.
Its input is the 128-dimensional feature vector x_v of each author. It runs
full-batch on the training graph (collaborations up to 2017). Node vectors go to
the shared decoder (three linear layers, hidden size 256, applied to the
elementwise product of the two node vectors), trained with binary cross-entropy
against uniformly sampled negative pairs. The epoch cap is 400 and the weights
are selected by validation Hits@50. Learning rate is 0.001, gradient norm is
clipped at 1.0 separately for encoder and decoder, and patience is 50 (the shared
default is 20; see limitations). All ten seeds use the same configuration.

**Validation edges as input.** The weights selected on validation are applied
without retraining to the graph that also contains the 2018 edges. Only test
Hits@K is reported for this variant, because the 2018 positives are inputs and
validation would no longer be a held-out measurement.

**Reproduction check.** The proposal requires test Hits@50 within 2 points of
48.10 (training graph) and 54.63 (with validation edges) before any analysis.
Three seed-0 attempts on a T4:

| attempt | change | best epoch | val Hits@50 (%) | test Hits@50 (%) | result |
|---|---|---:|---:|---:|---|
| 1 | shared loop, patience 20 | 94 | 35.69 | 29.43 | not reproduced |
| 2 | + gradient clipping 1.0 | 178 | 51.63 | 43.12 | not reproduced |
| 3 | + patience 50 | 365 | 57.17 | 48.13 | reproduced |

Without clipping the loss spiked every few dozen epochs and validation Hits@50
collapsed to near zero each time. With patience 20 the runs stopped while
validation was still rising. The ten-seed means are also inside the window:
47.21 against 48.10 (difference 0.89) and 54.00 against 54.63 (difference 0.63).

**Results over ten seeds (Hits@K × 100, mean ± sample standard deviation).**

| variant | split | Hits@20 | Hits@50 | Hits@100 |
|---|---|---:|---:|---:|
| training graph | validation | 44.37 ± 2.30 | 55.89 ± 1.44 | 61.59 ± 1.44 |
| training graph | test | 35.83 ± 2.01 | 47.21 ± 1.32 | 53.12 ± 1.46 |
| + 2018 edges | test | 41.43 ± 1.57 | 54.00 ± 1.70 | 61.06 ± 1.79 |

Adding the 2018 edges raises test Hits@50 by 6.79 points on average (5.83 to
7.61 per seed), and it raised it for every seed.

**Per seed.**

| seed | run | epochs run | best epoch | val Hits@50 | test Hits@50 | test Hits@50, + 2018 edges |
|---:|---|---:|---:|---:|---:|---:|
| 0 | earlier T4 run | 400 | 365 | 57.17 | 48.13 | 54.69 |
| 1 | Colab T4 | 400 | 396 | 56.80 | 48.14 | 54.75 |
| 2 | Colab T4 | 400 | 382 | 56.17 | 47.32 | 54.80 |
| 3 | Colab T4 | 371 | 321 | 57.50 | 48.85 | 56.46 |
| 4 | Colab T4 | 322 | 272 | 54.60 | 46.41 | 53.31 |
| 5 | Kaggle T4 | 264 | 214 | 53.16 | 44.57 | 50.40 |
| 6 | Kaggle T4 | 371 | 321 | 55.70 | 46.83 | 53.23 |
| 7 | Kaggle T4 | 400 | 375 | 56.77 | 48.30 | 55.53 |
| 8 | Kaggle T4 | 322 | 272 | 54.21 | 45.78 | 52.62 |
| 9 | Kaggle T4 | 388 | 338 | 56.83 | 47.76 | 54.24 |

**Cost.** One epoch takes 6.77 s of training in a 3-epoch probe (7.24 s with the
validation pass) and 7.13 to 8.44 s in the full runs, depending on the session
(about 7.75 s on Colab and 8.39 s on Kaggle). A seed takes 48.5 minutes on
average, and the ten seeds took 8.1 GPU hours in total.

**Comparison with common neighbours (role 1, local CPU seed-0 run).** On the
independent CPU run Adamic-Adar leads GraphSAGE overall by 5.49 points of test
Hits@50, but GraphSAGE hits 2,559 positives that have zero common neighbours,
where Adamic-Adar hits none. The two methods share 18,859 hits; 5,418 are
Adamic-Adar-only and 2,873 GraphSAGE-only. See the role-1 analysis for the bucket
tables.

## Limitations and risks

1. **Seed variance.** Across ten seeds test Hits@50 ranges from 44.57 to 48.85
   (standard deviation 1.32), so a single seed says little. Two seeds (5 and 8,
   44.57 and 45.78) fall below the 46.10 to 50.10 window on their own; the mean
   is inside it. The independent CPU run of another team member (46.91 and 53.04
   with the 2018 edges) lies inside the T4 range. Seeds 1-4 ran on Colab and seeds
   5-9 on Kaggle, with mean test Hits@50 of 47.68 and 46.65. The platforms differ in
   speed and software setup, so with four and five seeds this difference cannot be
   separated from seed noise.
2. **Patience 50 against the shared 20.** Patience was raised after the second
   reproduction check failed. The reason is validation-based (validation
   Hits@50 moves by 2 to 5 points between neighbouring epochs and was still
   rising at the stop epoch), but the reproduction criterion itself is on test,
   so the configuration was chosen with knowledge of test results. Other
   learned methods keep patience 20 in the role-1 report, which affects
   comparisons across methods.
3. **Gradient clipping** was added to the shared loop (off by default) after the
   first failed check.
4. **Learning rate** was chosen on validation Hits@50 under patience 20 (0.001
   against 0.01 without clipping, 0.001 against 0.0005 with clipping) and was
   not tuned again with patience 50. The early tuning runs computed test metrics
   although they were not recorded; the tuning code now never scores test pairs.
5. **Epoch cap.** Four of ten runs (seeds 0, 1, 2 and 7) used all 400 epochs, and
   seeds 1 and 2 reached their best epoch at 396 and 382, so these models may be
   slightly under-trained. The other six stopped early.
6. **Validation-edge variant** uses weights tuned without those edges; it
   measures the benefit of fresher edges at inference time, not a model trained
   on them. It has no validation numbers.
7. **Scores for the analysis.** The role-1 report (commit of 2 December) builds
   its bucket analysis from the independent CPU seed-0 run, not from these T4
   runs. The T4 score files are not part of the repository. Until they are
   handed over and the bucket tables are rebuilt, the AA/GraphSAGE comparison
   describes the CPU run only.
