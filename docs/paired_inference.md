# Paired 5x5 inference

`--paired-fold-eval` evaluates the source checkpoint at
`repetition_r/fold_f` on the target dataset generated with the same
`repetition_index=r` and `fold_index=f`. It requires all 25 source
checkpoints and writes one target result per pair under:

```text
logs_paired_5x5/<target>/Mortality24/<model>/_from_<source>/paired_5x5/<source-run>/
```

The run contains `repetition_0` through `repetition_4`, each with five
folds, `paired_eval_metadata.json`, `aggregated_test_metrics.json`, and
`accumulated_test_metrics.json`. The latter preserves YAIB's existing
`avg` and `std` fields. YAIB's `std` is the population standard deviation
divided by the square root of the number of results (an SEM-like value), and
the 25 values are correlated because the five inner folds in each repetition
share the same outer test partition.

Completion validation also requires exactly those 25 repetition/fold keys in
the aggregate file, matching AUC/PR values in every fold file, and means/std
values matching YAIB's aggregation formula within floating-point tolerance. If
all 25 fold files are already valid but an aggregate is missing or stale, a
resume regenerates the aggregates without rerunning those folds. A provenance
mismatch is an error rather than an opportunity to mix results.

Within-hospital paired evaluation keeps the original manifest-based
preprocessing. Cross-hospital mixed-frequency evaluation uses
`cross_hospital_mixed_source_preprocessing_v1`: for every source checkpoint,
the existing source training-frequency views are split with that checkpoint's
saved source manifest, and the existing YAIB recipes are fitted only on the
source training partition. The fitted recipes are then baked onto all target
frequency views. Target train, validation, and test rows never fit or refit
scalers, imputers, missingness indicators, feature generation, or GRU-D
statistics.

Historical source runs without serialized recipe caches are reconstructed from
their saved source manifests, source training-frequency processed views, and
the original preprocessing configuration. If those inputs are unavailable or
inconsistent, evaluation fails rather than fitting on target data. GRU-D
reference means are read from the source checkpoint's saved
`grud_reference_means` state; a legacy checkpoint without those means is
rejected for source-only cross-hospital evaluation.

New checkpoints also persist their source classification loss weights. Older
checkpoints without that optional field are evaluated without reconstructing
weights from target labels; exact source weighting is unavailable for those
artifacts.

The previous target-fitted cross-hospital implementation used a different
protocol and is not resumable as a corrected run. Corrected outputs carry the
explicit preprocessing protocol identifier; the mixed launcher stores
cross-hospital results under `logs_mixed_paired_5x5_source_preprocessing`.
They must use a new output location or be regenerated after an incompatibility
error.

The same source-only rule is available for single-frequency transfer with
`--source-only-paired-eval`. It validates all 25 source splits, using saved
manifests when present. Historical runs without manifests require an
explicit, verified `--paired-source-seed`; YAIB reconstructs the ordinary
single-frequency recipe partitions from the source cohort and stores the
reconstructed manifests only in the evaluation output. These results use a
separate `logs_paired_5x5_source_preprocessing` root; historical
`logs_paired_5x5` results are not rewritten or reused.

For historical source-only runs, reconstructed manifests are stored under
`<evaluation-output>/reconstructed_source_splits/`, beside the five
evaluation repetition directories. Metadata marks them as
`source_manifest_mode: reconstructed`; the supplied seed is user-asserted
and reconstruction-consistent with the supplied source cohort, but cannot be
independently proven to match training when the original training manifests
were not saved. Resumed evaluations validate the reconstructed manifest paths,
hashes, and layout before reusing completed folds. The original training run
and its checkpoints are never modified.

Mixed-frequency runs recover and verify the common seed from the 25 saved
source split manifests. Source-only single-frequency runs do the same when
manifests exist; historical runs require the explicit verified seed described
above. Legacy single-frequency commands without
`--source-only-paired-eval` retain their explicit `--paired-source-seed`
behavior and historical outputs.

The executable examples below use `SEED=0` only as a concrete example. Replace
it with the seed asserted for the selected source run before launching.

## Commands

Dry-run the default LSTM source matrix:

```bash
cd /home/mingzhul/projects/Simultaneous-EHR/repos/YAIB
./run_remaining_yaib_inference_conda.sh
```

Run one selected source/target configuration:

```bash
DRY_RUN=0 SEED=0 MODELS=LSTM \
  SOURCE_DATASETS=hirid TARGET_DATASETS=hirid_15min \
  ONLY=hirid:LSTM:hirid_15min \
  ./run_remaining_yaib_inference_conda.sh
```

Run HiRID 1h LSTM to HiRID 1h LSTM using all 25 checkpoints:

```bash
DRY_RUN=0 SEED=0 MODELS=LSTM \
  SOURCE_DATASETS=hirid TARGET_DATASETS=hirid \
  ONLY=hirid:LSTM:hirid \
  ./run_remaining_yaib_inference_conda.sh
```

Resume an interrupted run by repeating the same command. The script reuses
the deterministic paired output directory, preserves valid fold results, and
evaluates only missing folds. A metadata mismatch fails instead of mixing
experiments.

Run all eligible models and source/target configurations:

```bash
DRY_RUN=0 SEED=0 MODELS="LSTM GRUD Transformer" \
  ./run_remaining_yaib_inference_conda.sh
```

### 5×5 test splits and cross-hospital comparability

YAIB uses nested 5×5 cross-validation for these experiments. Five outer folds define the test partitions, and five inner folds define train/validation partitions within each outer training set. This produces 25 trained checkpoints and 25 test evaluations, but only five distinct outer test partitions.

The five checkpoint evaluations within an outer fold share the same test patients and are therefore correlated. The reported `std` is YAIB's existing standard-error-like aggregation over 25 results, not a measure based on 25 independent test samples. Statistical comparisons should account for this dependence.

**Within-hospital evaluation:** The model is evaluated on the original source-hospital test patients. Mixed-frequency paired evaluation reuses the saved source split manifests, preserving patient assignments across frequency representations.

**Cross-hospital evaluation:** Source-hospital patient assignments cannot be applied to a different hospital. The target hospital is independently partitioned using YAIB's existing stratified cross-validation algorithm, with the corresponding repetition/fold indices and splitting seed.

Using the same seed and algorithm should reproduce identical target partitions across experiments when cohort membership, labels, patient ordering, and split configuration are unchanged. However, this is not guaranteed solely by matching seed values.

Repeated cross-validation allows us to characterize performance variability across patient partitions. Identical target test partitions are not required to obtain valid performance estimates, but they are preferable for direct paired comparisons between training configurations because they reduce variation caused by test-set composition.

Therefore, comparisons between single-frequency and mixed-frequency training should distinguish verified fold-paired evaluations from comparisons based only on aggregate metrics.

The evaluation protocol should record the source seed, target split configuration, target cohort identity, and, where available, target split manifests or fingerprints to support reproducibility and comparison with historical experiments.

The 25 evaluations remain correlated: the five folds within each repetition
share an outer test partition. Fold-paired comparisons are legitimate only
when source checkpoint, target cohort, split seed, repetition/fold, and
preprocessing protocol all match. Historical single-frequency transfer
outputs are not silently rewritten; if they used target-fitted preprocessing,
they require a separately versioned rerun for a strict source-only
comparison.

### Source-only cross-hospital commands

The mixed runner remains within-hospital-only unless `TARGET_HOSPITALS` is set.
For HiRID to MIMIC-IV:

```bash
CPU=1 DRY_RUN=0 HOSPITALS=hirid TARGET_HOSPITALS=miiv \
  MODELS="LSTM GRUD" bash ./run_remaining_yaib_mixed_inference_conda.sh
```

For MIMIC-IV to HiRID:

```bash
CPU=1 DRY_RUN=0 HOSPITALS=miiv TARGET_HOSPITALS=hirid \
  MODELS="LSTM GRUD" bash ./run_remaining_yaib_mixed_inference_conda.sh
```

For single-frequency source-only transfer, opt in explicitly; this keeps the
historical launcher default unchanged:

```bash
CPU=1 DRY_RUN=0 SOURCE_ONLY_TRANSFER=1 SEED=1234 \
  SOURCE_DATASETS=hirid TARGET_DATASETS=miiv \
  MODELS="LSTM GRUD" bash ./run_remaining_yaib_inference_conda.sh
```

The source-only preprocessing fit uses source train patients only. Target
train/validation/test patients are transformed with that fitted recipe, and
GRU-D means come from the source checkpoint. A missing source schema or source
GRU-D means fails clearly instead of deriving state from target data; a
historical missing source manifest is handled only through the explicit,
verified-seed reconstruction path described above.

