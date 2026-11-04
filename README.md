# AI-Based Network Anomaly Detection and Mitigation in an SDN

Master's project (NGN & AI course): a **Random Forest** flow classifier trained on
**UNSW-NB15**, deployed in a **Ryu/OpenFlow** controller over a **Mininet** testbed,
with a safety-guarded mitigation policy (rate-limited, self-expiring, deduplicated
block rules). The AI pipeline runs on **Google Colab**; the SDN prototype runs on
a **local Ubuntu VM**.

Every number in this repository was produced by the code here — nothing is
hard-coded or copied from third-party reports.

## Results at a glance (held-out test split, 41,277 flows)

| detector | accuracy | precision | recall | F1 | FPR | ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest (800 trees)** | 0.868 | 0.808 | **0.830** | **0.819** | 0.110 | **0.945** |
| static rate/load threshold (FPR-matched on validation) | 0.632 | 0.392 | 0.047 | 0.084 | 0.041 | — |

- Operating point: threshold **0.7336**, chosen on validation to maximise recall
  subject to **val FPR ≤ 0.05** (achieved 0.0479, val recall 0.8367).
- Best params (3-fold CV **partial AUC @ FPR ≤ 0.05 = 0.8361**, 18 candidates):
  `n_estimators=800, max_depth=24, max_features=sqrt, min_samples_leaf=8`.
- Per-category attack recall on test: Recon 0.973, Exploits 0.944, DoS 0.910,
  Generic 0.888, Shellcode 0.713, Fuzzers 0.529, Analysis 0.176 (full table in
  `reports/tables/test_per_category_recall.csv`).
- Inference: **46.2 ms** per single-row `predict_proba` (per-tree overhead) vs
  **28 µs/flow** batched — the controller therefore classifies pending flows in
  one micro-batch per stats tick (`src/sdn/engine.py`).

Source of truth: `models/evaluation.json`, `models/metadata.json`.

## Repository layout

```
configs/            data.yaml, model.yaml, sdn.yaml (all tunables, seeds, safety caps)
data/               raw downloads + processed parquet splits (gitignored; rebuilt by pipeline)
models/             rf_model.joblib, feature_spec.json, metadata.json, evaluation.json,
                    threshold_baseline.json
notebooks/          01_data_preparation, 02_model_training, 03_evaluation (Colab)
reports/
  figures/          ROC/PR, confusion matrix, feature importance, category recall, ...
  tables/           cv_results.csv, test_metrics.md, per-category recall, split stats
  experiments/      SDN run artifacts (events JSONL, summaries) from the VM
  report.md         comparative report skeleton with the real tables/figures
scripts/            run_experiments.py, generate_traffic.py, setup_sdn_vm.sh
src/
  config.py         YAML config loader (single entry point)
  features.py       SINGLE SOURCE OF TRUTH for the 12-feature representation
  data/             download (kagglehub + verified mirrors), schema checks, preprocessing
  models/           train (CV grid + threshold), evaluate (metrics/plots), inference
  evaluation/       static threshold baseline, FPR-matched calibration
  sdn/              engine.py (framework-agnostic core), ryu_app.py (adapter),
                    mitigation.py (policy), topology.py, traffic.py, experiments.py
tests/              82 unit/integration tests incl. fake-Ryu harness for the controller
```

## Quickstart — AI pipeline (Google Colab)

1. Upload/clone this repository into Colab (`/content/ngn`).
2. Run the notebooks in order:
   - `notebooks/01_data_preparation.ipynb` — downloads UNSW-NB15 (verified by
     row count + sha256), cleans, removes train→test leakage, writes parquet splits.
   - `notebooks/02_model_training.ipynb` — CV grid search, FPR-constrained
     threshold, FPR-matched baseline, final test evaluation, artefacts + figures.
   - `notebooks/03_evaluation.ipynb` — comparison tables, category recall,
     latency, appendix on the rejected `ziya07` dataset.

Equivalent CLI (local or VM): `python -m src.data.preprocessing && python -m src.models.train`
(add `python -m src.models.evaluate` to refresh metrics/figures from the frozen model).

## Quickstart — SDN prototype (Ubuntu VM)

```bash
bash scripts/setup_sdn_vm.sh          # mininet + ovs + pinned ryu/eventlet
# terminal 1 — controller (TEST MODE = log-only by default):
PYTHONPATH=. ryu-manager src/sdn/ryu_app.py
# terminal 2 — run the experiment:
python3 scripts/run_experiments.py --detector model            # AI, log-only
python3 scripts/run_experiments.py --detector threshold        # non-AI baseline
python3 scripts/run_experiments.py --detector model --block    # real drop rules
```

The topology is a single OVS switch with client `h1` (10.0.0.1), server `h2`
(10.0.0.2) and attacker `h3` (10.0.0.3). The runner executes a baseline phase
(normal ping + paced UDP), then an attack phase (UDP flood), and writes a
timestamped summary plus the controller's full event log under
`reports/experiments/<run_id>/`.

**Safety defaults** (see `configs/sdn.yaml`): mitigation is enabled but in
**TEST MODE** (log-only); real blocking requires `--block` /
`SDN_TEST_MODE=0`. Blocks are rate-limited, self-expiring, per-flow deduplicated,
and never touch DHCP, broadcast/multicast, IPv6 ND, or configured protected hosts.

## Methodology (short form)

- **Dataset:** official UNSW-NB15 partitions (175,341 train / 82,332 test) from
  the Kaggle mirror `primus11/unsw-nb15-dataset` (file names are swapped; files
  are verified by content). Cleaning and every leakage check run in **model
  space** — the 12 features the classifier actually sees: 7,177 label-conflict
  and 86,435 duplicate rows dropped from training (2,978 and 36,192 from test),
  plus 1,885 test rows whose model-space signatures appear in training. A
  stratified 20% validation split is carved from the cleaned training partition
  (seed 42) and re-checked for overlap (measured: 0). Final splits: 65,383 /
  16,346 / 41,277. Details: `data/processed/preprocessing_report.json`.
- **Features (12):** `dur, spkts, dpkts, sbytes, dbytes, sload, dload, rate,
  smean, dmean, is_tcp, is_udp` — all derivable from bidirectional OpenFlow flow
  statistics. Dataset rows and live counters go through the **same** functions in
  `src/features.py` (with a 14-byte L2 header correction for OVS byte counters).
- **Model:** RandomForestClassifier only (course requirement), tuned by 3-fold
  stratified CV grid search (18 candidates) on **partial ROC-AUC @ FPR ≤ 0.05**;
  threshold selected on validation under an FPR cap; test split touched exactly
  once.
- **Baseline:** `rate > pps OR sload > bps` with thresholds calibrated on
  validation to the RF's FPR — comparison at equal false-alarm budget.
- **Controller:** Ryu app polls flow stats, pairs both directions per cookie,
  classifies eligible flows (≥8 packets, ≥1 s old) in one batched call per tick,
  and routes attacks through the mitigation policy. Flows are finalised on idle
  (2 s) or at a hard 10 s window so every flow gets exactly one accounting entry.

## Tests

```bash
pip install -r requirements.txt
pytest -q          # 82 tests: features, preprocessing, evaluation, baselines,
                   # engine, mitigation, inference, and the Ryu app via an
                   # in-process fake-Ryu harness (no OVS/root needed; also runs
                   # on Windows/macOS)
```

Mininet itself cannot run in the test suite (Linux + root only); the controller
logic is covered by the fake-Ryu integration tests, and the live demo is run on
the VM with the commands above.

## Reproducibility checklist

- [x] Dataset sources, sha256 hashes and expected row/label counts pinned in `configs/data.yaml`.
- [x] All splits derived deterministically (seed 42) and recorded in `split_assignments.csv`.
- [x] Leakage controls documented in `preprocessing_report.json` (dups, conflicts, cross-split).
- [x] Feature contract frozen in `models/feature_spec.json`; train and serve share one implementation.
- [x] Hyper-parameters, CV scores and library versions frozen in `models/metadata.json`.
- [x] Threshold strategy and validation metrics frozen in `evaluation.json`.
- [x] Baseline calibrated at the RF's validation FPR (recorded, not hand-tuned).
- [x] Figures/tables generated by code into `reports/` (manifests included).
- [x] Controller defaults to test mode; mitigation safeguards configurable in `configs/sdn.yaml`.
- [x] `pytest` suite green (82 tests) on a clean checkout.
- [ ] SDN experiment summary from the VM run (fill in `reports/report.md` §6 after the demo).

## Citations

- N. Moustafa and J. Slay, “UNSW-NB15: a comprehensive data set for network
  intrusion detection systems (UNSW-NB15 network data set)”, MilCIS 2015.
- Ryu SDN Framework; OpenFlow 1.3; Mininet; Open vSwitch; scikit-learn.

## Course-scope notes

- Single model (Random Forest) as required; the static threshold is a
  non-ML baseline for the comparative study, not a second learned model.
- The `ziya07` Kaggle dataset was screened and rejected as primary (1,000 rows,
  labels near-independent of features, RF AUC 0.556 ± 0.021, constant columns,
  unobtainable wavelet features); retained as an appendix study in
  `notebooks/03_evaluation.ipynb`.
