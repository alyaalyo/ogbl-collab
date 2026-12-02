# Role 1: analysis and report handoff

Evidence snapshot: 2026-12-02. Branch: `role1-final`, based on `sage-local`.
This branch contains no role-2 tuning queue changes. All commands below analyse
existing scores; they do not train models.

## Deliverables and scope

| Role-1 requirement | Available result |
|---|---|
| Shared data and evaluator | Official temporal split, deduplicated unweighted training graph, OGB Hits@20/50/100 |
| CN, AA, CN with AA tie-breaking | Validation/test score arrays and exact lexicographic hit-mask check |
| Training graph plus 2018 edges | CN/AA and unchanged selected GraphSAGE weights, test only |
| Common-neighbour, minimum-degree and repeat/new buckets | All six methods; original training cohorts retained for valinput |
| AA/GraphSAGE disagreements | Exact row indices, node IDs, hit flags and cohort attributes for both graphs |
| Main analysis and report assembly | Editable LaTeX, complete tables, four PNG/SVG figures and source archive |
| Reproducible handoff | Scores, manifests, audited JSON, sources and instructions in a ZIP |

The learned results are **one local seed per model**. They do not complete the
proposal's ten-seed team experiment. Final MLP/node2vec settings and seeds are
role 2's input; final GraphSAGE seeds and limitations are role 3's input.
Role 1 must refresh the analysis and editorial conclusions when these arrive.
Cross-machine reproduction by a teammate is still pending. No missing results
or error bars have been invented.

## Open or edit the report

- Main source: [`output/tex/team8_role1_report.tex`](../output/tex/team8_role1_report.tex),
  using the official, unmodified **NeurIPS 2026** template in `preprint` mode.
- Required style: [`neurips_2026.sty`](../output/tex/neurips_2026.sty).
  [Provenance and checksum](../output/tex/TEMPLATE.md) identify the author kit.
- Figures: [`output/figures/`](../output/figures/), four `role1_*.png` plus SVG versions.
- Overleaf upload: `output/artifacts/role1_overleaf.zip`. Upload as a new project;
  choose `team8_role1_report.tex` as the main document and **pdfLaTeX**.
- Complete evidence package: `output/artifacts/role1_handoff.zip`.

The `.tex` file contains editable text and tables, rather than a PDF wrapper.
Keep the `.sty` alongside it; both are included in the Overleaf archive.
It needs no Python, dataset, model weights or shell escape to compile. With a
local TeX distribution, run from `output/tex/`:

```text
pdflatex -interaction=nonstopmode -halt-on-error team8_role1_report.tex
pdflatex -interaction=nonstopmode -halt-on-error team8_role1_report.tex
```

Alternatively, run `tectonic team8_role1_report.tex` in that directory.
There are six explicit page sections. After changing text, check the six-page
project limit, tables and figures in the compiled PDF. Do not modify the
official style file or override its margins and font sizes to fit more text.

## Regenerate from the audited evidence

Use the existing pinned experiment environment (`requirements-lock.txt`) and
place the handoff's `scores/` and `results/` under the repository root. Download
the official dataset through the normal loader if `data/` is missing.

```powershell
.\.venv\Scripts\python.exe -m collab.buckets
.\.venv\Scripts\python.exe -m collab.buckets --valinput
.\.venv\Scripts\python.exe -m collab.finalize_role1
```

The final audit checks all 30 current score arrays, recorded OGB metrics,
pair-order manifests, source hashes, bucket totals/global thresholds, exact
intersection indices, CN+AA ordering and both GraphSAGE reproduction gates.
`--verify-weights` additionally repeats inference from the local selected
checkpoints and node2vec embeddings. Those large artifacts are excluded from
the ZIP; omit this flag on a recipient's machine. The delivered snapshot was
checked with the flag for all four local model/graph combinations. An audit
without the flag records an empty `weights_verified` list, not a new inference
verification.

Install report dependencies separately to keep the training environment intact:

```powershell
uv pip install --python .venv/Scripts/python.exe --target tmp/report-tools -r requirements-report.txt
$env:PYTHONPATH = 'tmp/report-tools'
.\.venv\Scripts\python.exe reports/build_role1.py --date 2026-12-02 --bundle
Remove-Item Env:PYTHONPATH
```

This writes LaTeX and figures, then creates both ZIP files. It does not invoke
a TeX compiler. If report packages are installed directly in an environment,
`make role1-report PY=... REPORT_PY=...` runs the audit and source generation
(Make uses POSIX shell syntax). **Regeneration overwrites the `.tex` file**;
preserve manual editorial changes first, or update the report generator.
Changing seeds/configurations also requires reviewing the narrative: the
current interpretation and some counts describe this evidence snapshot.

## Exact case exports and integrity

`output/artifacts/buckets_aa_sage_disagreements.csv.gz` has 8,291 rows;
`buckets_valinput_aa_sage_disagreements.csv.gz` has 9,466. Columns are `seed`,
`row_index`, `u`, `v`, `aa_hit`, `sage_hit`, `common_neighbors`, `min_degree`,
`repeat`. The index is zero-based in the official test-positive pair array.
Each row is an exclusive hit, and each variant contains both directions.
Use these node IDs as dataset identifiers, not inferred author identities.

The evidence ZIP includes score arrays, bucket NPZ indices, result records,
report sources, figures and `HANDOFF_SHA256.json`. The manifest identifies
every packaged file. Dataset and weights are excluded. The ZIP is intentionally
git-ignored; it can be shared separately. Hashes establish file identity;
suppliers must still guarantee official pair order for any new scores.

## Incorporating the teammates' final runs

Request the selected configuration, seed list, result records and finite
float32 score vectors in official OGB order. Ordinary methods need
`valid_pos` (60,084), `valid_neg` (100,000), `test_pos` (46,329), and `test_neg`
(100,000). Valinput supplies test only, using the same selected weights and
seeds as baseline GraphSAGE. Naming is
`scores/{method}_seed{seed}_{split}.npy`; records go in `results/{method}.jsonl`.
Keep original teammate methods separate from the `_local` reproductions.

Rebuild both bucket variants, then select the supplied method names explicitly:

```text
python -m collab.finalize_role1 --mlp mlp --node2vec node2vec --sage sage --sage-valinput sage_valinput
```

Missing score files, inconsistent metrics, stale buckets or a failed SAGE
reproduction gate stop the audit. Tables aggregate available seeds and use
sample standard deviation only for more than one seed. Recheck the method
settings, captions, seed-coverage statements and conclusions before replacing
the current six-page report with the team's final version.

## Role-1 speaking outline (about 2.5 minutes)

1. **0:00-0:30:** Explain the temporal split, shared unweighted graph, strict
   global negative threshold and fixed test cohorts.
2. **0:30-1:00:** AA reaches 52.40%, node2vec 49.21%, GraphSAGE 46.91% in these
   local runs. CN's tied scores explain its losses in the one-CN cohort;
   tie-breaking recovers 4,958 positives without losing CN hits.
3. **1:00-1:40:** 45.46% of positives have zero common neighbours. GraphSAGE
   recovers 2,559 there, but AA wins overall. Show the AA-only and SAGE-only
   counts; do not claim a tested ensemble or causal explanation.
4. **1:40-2:10:** Adding 2018 edges improves SAGE to 53.04% and AA to 63.06%.
   Cohorts remain defined on the original training graph. Repeat pairs are
   easier; the degree-zero cohort is empty.
5. **2:10-2:30:** State one-seed and protocol-history limits, then point to the
   exact disagreement exports and reproducible LaTeX/report package.
