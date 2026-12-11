#!/usr/bin/env bash
set -euo pipefail

# Manifest-based paired 5x5 evaluation for mixed-frequency YAIB models.
# Default: DRY RUN and same-hospital targets. Set TARGET_HOSPITALS explicitly
# to include cross-hospital mixed-frequency evaluation.
# Expected training layout:
#   $LOGS/hirid_mixed/hirid_mixed_1h_5min/Mortality24/LSTM/<timestamp>/
#   $LOGS/miiv_mixed/miiv_mixed_1h_15min/Mortality24/GRUD/<timestamp>/
#
# Selection:
#   HOSPITALS="hirid miiv"      (default)
#   TARGET_HOSPITALS=""          (default; each source hospital only)
#   TARGET_HOSPITALS="hirid miiv" (explicitly enable cross-hospital directions)
#   MODELS="ALL"                (default; discover model folders)
#   SOURCE_CONFIGS="ALL"        (default; discover frequency pairs)
#   TARGET_FREQUENCIES="1h 15min 5min" (default)
#   RUN_SELECTION="latest"      (latest COMPLETE source run, or "all")
#   RUN_TAG=""                  (optional exact timestamp folder)
#   ONLY=""                     (optional source_config:model:target_dataset)
#   DRY_RUN=1                    (default; DRY_RUN=0 to evaluate)
#   CPU=0                        (default; CPU=1 to pass --cpu to YAIB)
#   DIAGNOSE=0                   (set 1 to explain source-run validation failures)

DRY_RUN="${DRY_RUN:-1}"
CPU="${CPU:-0}"
DIAGNOSE="${DIAGNOSE:-0}"
HOSPITALS="${HOSPITALS:-hirid miiv}"
TARGET_HOSPITALS="${TARGET_HOSPITALS:-}"
MODELS="${MODELS:-ALL}"
SOURCE_CONFIGS="${SOURCE_CONFIGS:-ALL}"
TARGET_FREQUENCIES="${TARGET_FREQUENCIES:-1h 15min 5min}"
RUN_SELECTION="${RUN_SELECTION:-latest}"
RUN_TAG="${RUN_TAG:-}"
ONLY="${ONLY:-}"

ROOT="${ROOT:-/heinz-georgenas/users/mingzhul/Simultaneous-EHR/yaib}"
LOGS="${LOGS:-$ROOT/logs}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/mortality24}"
PAIRED_LOGS="${PAIRED_LOGS:-$ROOT/logs_mixed_paired_5x5_manifest}"
CROSS_PAIRED_LOGS="${CROSS_PAIRED_LOGS:-$ROOT/logs_mixed_paired_5x5_source_preprocessing}"
TASK="${TASK:-Mortality24}"
TASK_CONFIG="${TASK_CONFIG:-BinaryClassification}"
EVAL_SEED="${EVAL_SEED:-1234}"  # RNG setting only; NOT used to choose patients
YAIB_ENV="${YAIB_ENV:-/home/mingzhul/projects/Simultaneous-EHR/repos/YAIB/.conda/yaib}"
YAIB_CLI="${YAIB_CLI:-$YAIB_ENV/bin/icu-benchmarks}"
YAIB_PYTHON="${YAIB_PYTHON:-$YAIB_ENV/bin/python}"
SYSTEM_PYTHON="${SYSTEM_PYTHON:-python3}"
REPO_DIR="${REPO_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"

if [[ "$DRY_RUN" != 0 && "$DRY_RUN" != 1 ]]; then
  echo "ERROR: DRY_RUN must be 0 or 1" >&2; exit 2
fi
if [[ "$CPU" != 0 && "$CPU" != 1 ]]; then
  echo "ERROR: CPU must be 0 or 1" >&2; exit 2
fi
if [[ "$DIAGNOSE" != 0 && "$DIAGNOSE" != 1 ]]; then
  echo "ERROR: DIAGNOSE must be 0 or 1" >&2; exit 2
fi
if [[ "$RUN_SELECTION" != latest && "$RUN_SELECTION" != all ]]; then
  echo "ERROR: RUN_SELECTION must be latest or all" >&2; exit 2
fi
if [[ "$DRY_RUN" == 0 && ( ! -x "$YAIB_CLI" || ! -x "$YAIB_PYTHON" ) ]]; then
  echo "ERROR: YAIB executable/environment not found: $YAIB_CLI / $YAIB_PYTHON" >&2; exit 2
fi
if ! command -v "$SYSTEM_PYTHON" >/dev/null 2>&1; then
  echo "ERROR: Python is needed for checking source completeness: $SYSTEM_PYTHON" >&2; exit 2
fi

contains() { [[ " $1 " == *" $2 "* ]]; }

# All 25 folds must have a checkpoint, source config, manifest and finite test metrics.
# Confirm mixed_frequency.json training names when the file is available.
complete_source_run() {
  local run_dir="$1" pair="$2"
  "$SYSTEM_PYTHON" - "$run_dir" "$pair" "$DIAGNOSE" <<'PY_CHECK'
import json, math, sys
from pathlib import Path
run, pair, diagnose_arg = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
diagnose = diagnose_arg == '1'

def fail(message):
    if diagnose:
        print(f"SOURCE CHECK FAILED: {run}: {message}", file=sys.stderr)
    sys.exit(1)

meta = run / "mixed_frequency.json"
if meta.is_file():
    try:
        data = json.loads(meta.read_text())
        actual = set(data["train_frequency_dirs"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        fail(f"cannot read mixed_frequency.json ({error})")
    expected = set(pair.split("_"))
    if actual != expected:
        fail(f"frequency mismatch: directory expects {sorted(expected)}, metadata has {sorted(actual)}")
for r in range(5):
    for f in range(5):
        folder = run / f"repetition_{r}" / f"fold_{f}"
        for filename in ("train_config.gin", "split_manifest.parquet"):
            if not (folder / filename).is_file():
                fail(f"missing {folder / filename}")
        if not any((folder / name).is_file() for name in (
            "model.ckpt", "model-v1.ckpt", "last.ckpt", "model.joblib", "last.joblib"
        )):
            fail(f"missing supported model checkpoint in {folder}")
        metrics_path = folder / "test_metrics.json"
        try:
            metrics = json.loads(metrics_path.read_text())
            if not isinstance(metrics, dict):
                fail(f"{metrics_path} is not a JSON object")
            for key in ("AUC", "PR"):
                value = metrics.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    fail(f"{metrics_path}: metric {key} is missing, nonnumeric, or nonfinite")
        except (OSError, ValueError, TypeError) as error:
            fail(f"invalid {metrics_path}: {error}")
sys.exit(0)
PY_CHECK
}

# Prints eligible source-run paths in chronological (timestamp) order.
source_runs() {
  local base="$1" pair="$2" run
  local -a valid=()
  for run in "$base"/20*; do
    [[ -d "$run" ]] || continue
    [[ -z "$RUN_TAG" || "$(basename "$run")" == "$RUN_TAG" ]] || continue
    if complete_source_run "$run" "$pair"; then
      valid+=("$run")
    else
      echo "NOTICE: incomplete/incompatible 5x5 training run ignored: $run" >&2
    fi
  done
  if (( ${#valid[@]} == 0 )); then return 0; fi
  if [[ "$RUN_SELECTION" == all ]]; then
    printf '%s\n' "${valid[@]}"
  else
    if (( ${#valid[@]} > 1 )); then
      echo "NOTICE: ${#valid[@]} completed runs found; using latest $(basename "${valid[${#valid[@]}-1]}") under $base" >&2
    fi
    printf '%s\n' "${valid[${#valid[@]}-1]}"
  fi
}

# Only used with DRY_RUN=0. Validates that skipping a completed evaluation is safe.
# The actual CLI still enforces provenance on new and resumed evaluations.
output_status() {
  local output="$1" source_run="$2" source_config="$3" target="$4" model="$5" frequency="$6" target_dir="$7" cross_hospital="$8"
  "$YAIB_PYTHON" - "$output" "$source_run" "$source_config" "$target" "$model" "$frequency" "$target_dir" "$EVAL_SEED" "$cross_hospital" <<'PY'
import hashlib, json, sys
from pathlib import Path
from icu_benchmarks.paired_inference import validate_completed_paired_run, checkpoint_file
out, source, source_name, target, model, frequency, target_dir, seed, cross_hospital = sys.argv[1:]
out, source = Path(out), Path(source)
if not out.exists() or not any(out.iterdir()):
    print("new"); sys.exit(0)
try:
    metadata = json.loads((out / "paired_eval_metadata.json").read_text())
    if not isinstance(metadata, dict): raise ValueError("not a metadata object")
    checks = {
        "source_training_run": str(source.resolve()),
        "source_dataset": source_name,
        "target_dataset": target,
        "model": model,
        "target_frequency": frequency,
        "target_data_dir": str(Path(target_dir).resolve()),
        "split_protocol": "manifest_based",
        "seed": int(seed),
    }
    if any(metadata.get(key) != value for key, value in checks.items()):
        raise ValueError("run identity or evaluation settings differ")
    if cross_hospital == "1" and (
        metadata.get("evaluation_protocol") != "cross_hospital_mixed"
        or metadata.get("preprocessing_protocol") != "cross_hospital_mixed_source_preprocessing_v1"
    ):
        print("resume")
        sys.exit(0)
    source_manifests = metadata["source_manifests"]
    checkpoint_hashes = metadata["checkpoint_sha256"]
    if len(source_manifests) != 25 or len(checkpoint_hashes) != 25:
        raise ValueError("incomplete saved provenance")
    for r in range(5):
        for f in range(5):
            key = f"repetition_{r}/fold_{f}"
            folder = source / key
            manifest = folder / "split_manifest.parquet"
            if source_manifests[key]["path"] != str(manifest.resolve()):
                raise ValueError(f"manifest path changed: {key}")
            if hashlib.sha256(manifest.read_bytes()).hexdigest() != source_manifests[key]["sha256"]:
                raise ValueError(f"source manifest changed: {key}")
            checkpoint = checkpoint_file(folder)
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hashes[key]:
                raise ValueError(f"source checkpoint changed: {key}")
except (OSError, ValueError, KeyError, TypeError) as error:
    print(f"ERROR: existing output incompatible or provenance changed: {error}", file=sys.stderr)
    sys.exit(2)
if metadata.get("status") == "complete":
    try:
        validate_completed_paired_run(out)
    except (ValueError, OSError):
        print("resume")
    else:
        # Cross-hospital completion also needs CLI-side target split and
        # source-only preprocessing validation before it may be skipped.
        if cross_hospital == "1":
            print("resume")
            sys.exit(0)
        print("complete")
else:
    print("resume")
PY
}

planned=0
completed=0
succeeded=0
failed=0
selected=0

cd -- "$REPO_DIR"
for hospital in $HOSPITALS; do
  case "$hospital" in hirid|miiv) ;; *) echo "ERROR: unsupported hospital: $hospital" >&2; exit 2 ;; esac
  target_hospital_list="${TARGET_HOSPITALS:-$hospital}"
  for target_hospital in $target_hospital_list; do
    case "$target_hospital" in hirid|miiv) ;; *) echo "ERROR: unsupported target hospital: $target_hospital" >&2; exit 2 ;; esac
    cross_hospital=0
    [[ "$hospital" == "$target_hospital" ]] || cross_hospital=1
  paired_logs_root="$PAIRED_LOGS"
  if (( cross_hospital )); then
    paired_logs_root="$CROSS_PAIRED_LOGS"
  fi
  for config_dir in "$LOGS/${hospital}_mixed"/"${hospital}_mixed_"*; do
    [[ -d "$config_dir" ]] || continue
    source_config="$(basename "$config_dir")"
    pair="${source_config#${hospital}_mixed_}"
    if [[ ! "$pair" =~ ^(1h|15min|5min)_(1h|15min|5min)$ ]]; then
      echo "NOTICE: skipping unrecognized mixed configuration: $config_dir" >&2
      continue
    fi
    if [[ "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
      echo "NOTICE: skipping duplicate-frequency configuration: $config_dir" >&2
      continue
    fi
    [[ "$SOURCE_CONFIGS" == ALL ]] || contains "$SOURCE_CONFIGS" "$source_config" || continue
    model_root="$config_dir/$TASK"
    [[ -d "$model_root" ]] || continue
    for model_dir in "$model_root"/*; do
      [[ -d "$model_dir" ]] || continue
      model="$(basename "$model_dir")"
      [[ "$MODELS" == ALL ]] || contains "$MODELS" "$model" || continue
      mapfile -t runs < <(source_runs "$model_dir" "$pair")
      if (( ${#runs[@]} == 0 )); then
        echo "SKIP: no completed source runs: $source_config / $model" >&2
        continue
      fi
      for run_dir in "${runs[@]}"; do
        run_tag="$(basename "$run_dir")"
        for freq in $TARGET_FREQUENCIES; do
          case "$freq" in
            1h) target="$target_hospital" ;;
            15min) target="${target_hospital}_15min" ;;
            5min) target="${target_hospital}_5min" ;;
            *) echo "ERROR: unsupported test frequency: $freq" >&2; exit 2 ;;
          esac
          [[ -z "$ONLY" || "$ONLY" == "$source_config:$model:$target" ]] || continue
          selected=$((selected + 1))
          target_dir="$DATA_ROOT/$target"
          if [[ ! -d "$target_dir" ]]; then
            echo "ERROR: missing target dataset: $target_dir" >&2
            failed=$((failed + 1))
            continue
          fi
          output="$paired_logs_root/${hospital}_mixed/$source_config/$TASK/$model/$run_tag/$target"
          target_train_args=()
          if (( cross_hospital )); then
            for train_frequency in ${pair//_/ }; do
              case "$train_frequency" in
                1h) train_dataset="$target_hospital" ;;
                15min) train_dataset="${target_hospital}_15min" ;;
                5min) train_dataset="${target_hospital}_5min" ;;
                *) echo "ERROR: unsupported source training frequency: $train_frequency" >&2; exit 2 ;;
              esac
              target_train_args+=("$train_frequency=$DATA_ROOT/$train_dataset")
            done
          fi
          cmd=("$YAIB_CLI" evaluate \
            -d "$target_dir" -n "$target" -t "$TASK_CONFIG" -tn "$TASK" -m "$model" \
            -sn "$source_config" --source-dir "$run_dir" --paired-fold-eval \
            --test-frequency-dir "$freq=$target_dir" \
            --paired-run-dir "$output" -l "$paired_logs_root" -s "$EVAL_SEED")
          if (( cross_hospital )); then
            cmd+=(--cross-hospital-mixed-eval --target-train-frequency-dirs "${target_train_args[@]}")
          fi
          if [[ "$CPU" == 1 ]]; then
            cmd+=(--cpu)
          fi
          if [[ "$DRY_RUN" == 1 ]]; then
            printf 'DRY RUN: %s | %s | %s | %s\n  ' "$source_config" "$model" "$run_tag" "$target"
            printf '%q ' "${cmd[@]}"
            printf '\n'
            planned=$((planned + 1))
            continue
          fi
          if ! status="$(output_status "$output" "$run_dir" "$source_config" "$target" "$model" "$freq" "$target_dir" "$cross_hospital")"; then
            echo "FAILED: output validation: $output" >&2
            failed=$((failed + 1))
            continue
          fi
          if [[ "$status" == complete ]]; then
            echo "SKIP COMPLETE: $source_config | $model | $run_tag | $target"
            completed=$((completed + 1))
            continue
          fi
          planned=$((planned + 1))
          echo "EVAL ($status): $source_config | $model | $run_tag | $target"
          if "${cmd[@]}"; then
            succeeded=$((succeeded + 1))
          else
            echo "FAILED EVAL: $source_config | $model | $run_tag | $target" >&2
            failed=$((failed + 1))
          fi
        done
      done
    done
  done
  done
done

printf 'SUMMARY: selected=%d planned=%d completed=%d succeeded=%d failed=%d dry_run=%s\n' \
  "$selected" "$planned" "$completed" "$succeeded" "$failed" "$DRY_RUN"
if [[ "$selected" -eq 0 ]]; then
  echo "ERROR: no eligible inference configuration was found. Check LOGS, data paths, and filters." >&2
  exit 1
fi
[[ "$failed" -eq 0 ]]
