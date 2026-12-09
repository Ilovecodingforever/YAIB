#!/usr/bin/env bash
set -euo pipefail

# Run from the root of your YAIB repository with its Python environment active.
# Pilot experiment: one repetition and one of five folds, max 30 epochs.
# Uses prior sampled hyperparameters from the archived December 7-8 runs.
# Important: this script does NOT perform hyperparameter tuning.

DATA_ROOT=/heinz-georgenas/users/mingzhul/Simultaneous-EHR/yaib/data/mortality24
LOG_DIR=../yaib_logs/
DATASET_NAME=hirid_mixed_grud_vs_lstm_30epochs
SEED=2222  # From the earlier mixed-frequency example; confirm against the actual prior run command.

COMMON=(
  -d "${DATA_ROOT}/hirid"
  -n "${DATASET_NAME}"
  -t BinaryClassification
  -tn Mortality24
  -l "${LOG_DIR}"
  --seed "${SEED}"
  --profile
  --train-frequency-dirs
    "1h=${DATA_ROOT}/hirid"
    "5min=${DATA_ROOT}/hirid_5min"
  --test-frequency-dir
    "15min=${DATA_ROOT}/hirid_15min"
)

SHARED_GIN=(
  'execute_repeated_cv.cv_repetitions=5'
  'execute_repeated_cv.cv_folds=5'
  'execute_repeated_cv.cv_repetitions_to_train=1'
  'execute_repeated_cv.cv_folds_to_train=1'
  'train_common.epochs=30'
  'train_common.patience=10'
  'train_common.batch_size=64'
)

# Prior LSTM: 75 hidden units, 2 layers, lr=0.00013694104431206318
python -m icu_benchmarks.run train "${COMMON[@]}" -m LSTM -hp \
  "${SHARED_GIN[@]}" \
  'LSTMNet.hidden_dim=75' \
  'LSTMNet.layer_dim=2' \
  'Adam.lr=0.00013694104431206318'

# Prior GRU-D: 54 hidden units, 3 layers, dropout 0.1750910956,
# lr=0.0000372149266573684; requires fteufel-style decay init and optimized nn.GRU.
python -m icu_benchmarks.run train "${COMMON[@]}" -m GRUD -hp \
  "${SHARED_GIN[@]}" \
  'GRUDNet.hidden_dim=54' \
  'GRUDNet.layer_dim=3' \
  'GRUDNet.dropout=0.1750910956028458' \
  'Adam.lr=3.72149266573684e-05'

printf '\nCompleted. Compare the two new timestamped run directories under %s/%s/Mortality24/{LSTM,GRUD}/\n' "$LOG_DIR" "$DATASET_NAME"
