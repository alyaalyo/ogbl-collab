# Role 2 execution plan (28 November 2026)

Scope: shared decoder/loss/sampler, node2vec, features-only MLP, ten seeds per
method, reproducible repository/environment, and dataset/setup/methods report
sections. Existing `*_local` seed-0 results remain preliminary, separate records.

## Ordered experiments

`python -m collab.role2` performs the following fixed CPU plan sequentially:

1. MLP selection on seed 0: learning rate `{0.001, 0.01}`, dropout `{0, 0.3}`,
   patience `{20, 50}` (eight candidates). The shared 400-epoch cap is unchanged.
   The patience comparison addresses the early-stopping issue in the midway
   report; it does not silently replace the shared default for other methods.
2. Node2vec epoch budget on seed 0: `{1, 3, 5}` skip-gram epochs at p=q=1,
   decoder lr=0.01, dropout=0, patience=20. Choose on validation Hits@50.
3. At that fixed embedding budget, compare all nine p,q pairs from `{0.5, 1, 2}`
   and both decoder learning rates `{0.001, 0.01}` (18 decoder trials). Dropout
   remains 0 and patience 20. This is staged selection, not an exhaustive joint
   grid over budgets, p, q and decoder parameters.
4. Freeze both winning configurations and export/train seeds 0-9 for each.
   Seed 0 reuses its selected tuning weights; seeds 1-9 train independently.
   Only these final configurations receive test evaluation. Each run saves all
   four score arrays in official pair order under `mlp_final` / `node2vec_final`.
5. After each ten-seed series, regenerate mean/sample-standard-deviation metrics
   and bucket tables. Review these results and finish the role-2 report section.

Architecture, loss, uniform negatives, node2vec dimension 128, ten walks of
length 40, context size 10, embedding Adam lr=0.01 and decoder hidden size 256
remain fixed. Positive batch size is 65,536; evaluation batch size 32,768 reduces
memory use. Two Torch CPU threads are used. Ties select the first candidate in
the documented loop order; smaller embedding budgets are considered first.

Trials receive only validation pairs, and the shared loop's `score_test=False`
also prevents accessing test pairs. Selection rejects records containing test
metrics. Legacy node2vec grid and GraphSAGE tuning now use that mode too.
Previous exploratory test results are retained and disclosed; these changes
cannot retroactively make those earlier experiments validation-only.

## Resume and pause

PowerShell, from the repository root:

```powershell
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
.\.venv\Scripts\python.exe -u -m collab.role2
```

The current launch runs in the background. Do not start a second instance; a
process lock rejects duplicate queues. To request a safe pause from another
terminal:

```powershell
.\.venv\Scripts\python.exe -m collab.role2 --pause
Get-Content logs/role2_status.json
```

Wait for `state: paused` before shutting down. Decoder checkpoints are saved
atomically every epoch; embedding checkpoints every 100 batches and at epoch
boundaries. Pausing can therefore take an epoch or up to 100 embedding batches.
Resume with `python -m collab.role2 --resume` in the same environment. After an
unexpected exit without a pause request, the normal command resumes too.

Stage-specific commands accept `--stage mlp-tune`, `node2vec-tune`, `tune`, or
`final`. The final stage requires both selections. Resuming without `--stage`
continues the complete plan, skipping validated completed work.

Keep this checkout on branch `role2`, and the computer awake while running.
The queue never commits/pushes results or sends messages automatically.

## Evidence and artifacts

| Artifact | Location |
|---|---|
| Immutable plan, dependency versions and data hashes | `results/role2/plan.json` |
| Validation-only trial records | `results/role2/trials/*.json` |
| Winners and candidate validation metrics | `results/role2/selection.json` |
| Current stage / epoch | `logs/role2_status.json` |
| Background output / errors | `logs/role2.stdout.log`, `logs/role2.stderr.log` |
| Full trial validation histories | `logs/role2/*_history.json` |
| Resumable checkpoints and selected weights | `checkpoints/role2/` |
| Cached embeddings, settings and hashes | `embeddings/role2/` |
| Final metrics | `results/mlp_final.jsonl`, `results/node2vec_final.jsonl` |
| Final per-pair scores | `scores/{mlp,node2vec}_final_seed{k}_{split}.npy` |

An existing plan must match configuration, data and package versions. Completed
trials verify selected-weight hashes; embedding caches verify their hashes and
configuration. Final completed records verify configuration, score shape/type,
finite values and official metrics before skipping. Embeddings are reused
between decoder candidates, while each embedding budget has its own training
and resume state. Earlier local artifacts are not overwritten or relabeled.

## Verification and remaining work

Tests cover validation-only access with unusable test inputs, deterministic
selection, application of the selected settings to all 20 final runs, final
score export without retraining, cache/data mismatch checks, safe decoder and
embedding pauses, exact resumed embeddings, and preservation of an old
checkpoint if writing the next one fails. Existing shared, heuristic, bucket
and GraphSAGE checks remain part of `make check`.

A new Python 3.11 environment was installed from `requirements-lock.txt` under
`tmp/role2-clean-env` on this Windows computer; all 42 installed dependencies are
compatible. Windows-only transitive dependency `colorama` is now pinned too.
All 34 unit tests and four shared self-tests passed in that new environment.
This checks a fresh environment on the same host, not a separate teammate's
machine or Colab/T4. A separate-machine full run remains a final handoff check.

The queue has started with MLP tuning. Final configurations, ten-seed metrics,
timing totals and final report conclusions are pending. Budget multiple days
on this CPU: observed preliminary runs took about 38 minutes for MLP and
57 minutes for three node2vec embedding epochs, but tuning settings, walk bias,
patience and the workload can change runtime substantially. No final quality
or completion date is inferred from these preliminary timings.

After completion: audit the 80 final score arrays and both ten-seed records,
review aggregate/bucket results, complete [report text](report-role2.md), update
the PR with verified results, and provide artifacts for the teammate's fresh run.
