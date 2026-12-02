# One-command entry points. `make all` = full pipeline from a clean checkout.
PY      ?= .venv/bin/python
REPORT_PY ?= $(PY)
RUN      = PYTHONWARNINGS=ignore $(PY) -u -m
SEEDS   ?= 0-9
FINAL_DIR ?= runs/final
THREADS ?= 2
SKIP_ENV ?= 0
TECTONIC ?= tectonic
FINAL_ENV = COLLAB_CKPT="$(abspath $(FINAL_DIR))/checkpoints" COLLAB_SCORES="$(abspath $(FINAL_DIR))/scores" COLLAB_RESULTS="$(abspath $(FINAL_DIR))/results"
DEVICE  ?= auto
# node2vec (p, q) picked by `make node2vec-grid` on validation Hits@50
N2V_P   ?= 1
N2V_Q   ?= 1
# GraphSAGE lr picked by `make sage-tune` on validation Hits@50
SAGE_LR ?= 0.001
# patience 50 (shared default is 20): validation Hits@50 is noisy epoch to epoch, 20 stopped runs too early
SAGE_PATIENCE ?= 50

.PHONY: all env check midway midway-role1 role1-analysis role1-report buckets mlp node2vec-grid node2vec heuristics sage sage-probe sage-tune summary clean

all: final

.PHONY: final final-tune report
ifeq ($(SKIP_ENV),0)
final: env
endif
final:
	$(MAKE) check
	$(FINAL_ENV) $(RUN) collab.final_experiment --device $(DEVICE) --threads $(THREADS)

report:
	cd output/tex && $(TECTONIC) team8_report.tex

TUNE_METHOD ?= all
final-tune:
	$(FINAL_ENV) $(RUN) collab.final_experiment --device $(DEVICE) --threads $(THREADS) --tune-only $(TUNE_METHOD)

env:            ## pinned virtualenv (needs uv: https://docs.astral.sh/uv/)
	uv venv --allow-existing --python "$$(cat .python-version)" .venv
	uv pip sync --python $(PY) requirements-lock.txt

check:          ## fast toy-data tests of the shared code
	$(RUN) collab.selftest
	$(PY) -m unittest collab.test_heuristics collab.test_buckets collab.test_sage collab.test_resume collab.test_local_pipeline collab.test_sage_local collab.test_finalize_role1 collab.test_final_experiment

midway:         ## midway-check runs: features-only MLP + node2vec (p=q=1, 3 skip-gram epochs), seed 0
	$(RUN) collab.mlp --seeds 0 --device $(DEVICE)
	$(RUN) collab.node2vec --p 1 --q 1 --n2v_epochs 3 --seeds 0 --device $(DEVICE)
	$(RUN) collab.summarize

mlp:            ## features-only MLP, all seeds
	$(RUN) collab.mlp --seeds $(SEEDS) --device $(DEVICE)

node2vec-grid:  ## 9 (p, q) configs, seed 0, select on validation Hits@50
	$(RUN) collab.node2vec --grid --seeds 0 --device $(DEVICE)

node2vec:       ## chosen (p, q), all seeds
	$(RUN) collab.node2vec --p $(N2V_P) --q $(N2V_Q) --seeds $(SEEDS) --device $(DEVICE)

heuristics:     ## role 1 midway: deterministic CN and AA on the training-only graph
	$(RUN) collab.heuristics

midway-role1: heuristics summary  ## role 1 preliminary results, no learned-model training

role1-analysis:  ## deterministic baselines, test-only valinput, and available-score bucket reports
	$(RUN) collab.heuristics --tie_break
	$(RUN) collab.heuristics --valinput
	$(RUN) collab.buckets
	$(RUN) collab.buckets --valinput
	$(RUN) collab.summarize

buckets:        ## rebuild bucket reports from existing scores, without training
	$(RUN) collab.buckets
	$(RUN) collab.buckets --valinput

role1-report: buckets  ## existing scores -> audited LaTeX and handoff ZIP; needs report extras
	$(RUN) collab.finalize_role1
	$(REPORT_PY) reports/build_role1.py --bundle

sage-probe:     ## role 3: 3 epochs, times one epoch (decides whether the fallback is needed)
	$(RUN) collab.sage --probe --device $(DEVICE)

sage-tune:      ## role 3: lr in {1e-3, 1e-2}, seed 0, validation only
	$(RUN) collab.sage --tune --device $(DEVICE)

sage:           ## role 3: GraphSAGE, all seeds, plus "val as input" re-scoring (no retraining)
	$(RUN) collab.sage --seeds $(SEEDS) --lr $(SAGE_LR) --patience $(SAGE_PATIENCE) --device $(DEVICE)

summary:
	$(RUN) collab.summarize

clean:          ## drop generated artefacts (keeps data/ and results/)
	rm -rf scores checkpoints embeddings logs
