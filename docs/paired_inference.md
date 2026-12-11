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

Paired mode keeps YAIB's current preprocessing. In particular, preprocessing
statistics may be fitted using the target training subset during inference;
this protocol fixes checkpoint-to-test-partition pairing, not source-scaler
reuse.

The source seed is not present in the current saved Gin or Lightning metadata.
Provide the seed assertion explicitly with both `--seed` and
`--paired-source-seed`; the CLI rejects mismatches. The recorded
`source_seed_status` is therefore user-supplied and unverified by source
artifacts, not an automatically recovered seed. The workflow's single `SEED`
value applies to every selected source run; run separate source subsets when
their training seeds differ.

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

