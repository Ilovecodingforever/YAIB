import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import gin
from pytorch_lightning import seed_everything

from icu_benchmarks.constants import RunMode
from icu_benchmarks.data.split_process_data import preprocess_data, preprocess_mixed_frequency_data
from icu_benchmarks.data.target_transform import TargetTransform
from icu_benchmarks.models.train import train_common
from icu_benchmarks.models.utils import JsonResultLoggingEncoder
from icu_benchmarks.profiling import RuntimeProfiler
from icu_benchmarks.paired_inference import (
    PAIRED_FOLDS,
    PAIRED_REPETITIONS,
    checkpoint_file,
    fold_result_is_valid,
    source_run_from_dir,
    resolve_gin_value,
    validate_source_run,
)
from icu_benchmarks.run_utils import aggregate_results, log_full_line
from icu_benchmarks.wandb_utils import wandb_log


@gin.configurable
def execute_repeated_cv(
    data_dir: Path,
    log_dir: Path,
    seed: int,
    eval_only: bool = False,
    train_size: Optional[int] = None,
    load_weights: bool = False,
    source_dir: Path = Path(""),
    cv_repetitions: int = 5,
    cv_repetitions_to_train: Optional[int] = None,
    cv_folds: int = 5,
    cv_folds_to_train: Optional[int] = None,
    reproducible: bool = True,
    debug: bool = False,
    generate_cache: bool = False,
    load_cache: bool = False,
    test_on: str = "test",
    mode: RunMode = RunMode.classification,
    pretrained_imputation_model: Optional[str] = None,
    cpu: bool = False,
    verbose: bool = False,
    wandb: bool = False,
    complete_train: bool = False,
    paired_fold_eval: bool = False,
    frequency_data_dirs: Optional[dict[str, Path]] = None,
    profile: bool = False,
    profile_interval_seconds: float = 0.1,
) -> float:
    """Preprocesses data and trains a model for each fold.

    Args:

        complete_train: Use the full data for training instead of held out test splits.
        wandb: Use wandb for logging.
        data_dir: Path to the data directory.
        log_dir: Path to the log directory.
        seed: Random seed.
        eval_only: Whether to only evaluate the model.
        train_size: Fixed size of train split (including validation data).
        load_weights: Whether to load weights from source_dir.
        source_dir: Path to the source directory.
        cv_folds: Number of folds for cross validation.
        cv_folds_to_train: Number of folds to use during training. If None, all folds are trained on.
        cv_repetitions: Amount of cross validation repetitions.
        cv_repetitions_to_train: Amount of training repetitions. If None, all repetitions are trained on.
        reproducible: Whether to make torch reproducible.
        debug: Whether to load less data and enable more logging.
        generate_cache: Whether to generate and save cache.
        load_cache: Whether to load previously cached data.
        test_on: Dataset to test on. Can be "test" or "val" (e.g. for hyperparameter tuning).
        mode: Run mode. Can be one of the values of RunMode
        pretrained_imputation_model: Use a pretrained imputation model.
        cpu: Whether to run on CPU.
        verbose: Enable detailed logging.
        profile: Enable optional per-fold runtime and resource profiling.
        profile_interval_seconds: Process-memory sampling interval for profiling.
    Returns:
        The average native-unit MSE for regression, or loss for other run modes.
    """
    if paired_fold_eval:
        if not eval_only or not load_weights or complete_train:
            raise ValueError("paired fold evaluation requires evaluation with loaded weights")
        if cv_repetitions != PAIRED_REPETITIONS or cv_folds != PAIRED_FOLDS:
            raise ValueError("paired fold evaluation requires cv_repetitions=5 and cv_folds=5")
        source_run_from_dir(source_dir)
        validate_source_run(source_dir)
        cv_repetitions_to_train = PAIRED_REPETITIONS
        cv_folds_to_train = PAIRED_FOLDS
    elif not cv_repetitions_to_train:
        cv_repetitions_to_train = cv_repetitions
    if not paired_fold_eval and not cv_folds_to_train:
        cv_folds_to_train = cv_folds
    source_transform = TargetTransform.load(source_dir) if load_weights and mode == RunMode.regression else None
    if frequency_data_dirs is not None and (complete_train or generate_cache or load_cache):
        raise ValueError("Mixed-frequency mode does not support complete training or preprocessing caches yet.")
    if frequency_data_dirs is not None and _query_gin("preprocess.split_reference_outcomes_path") is not None:
        raise ValueError("Mixed-frequency mode does not support reference-based splitting.")
    agg_loss = 0
    seed_everything(seed, reproducible)
    if complete_train:
        logging.info("Will train full model without cross validation.")
        cv_repetitions_to_train = 1
        cv_folds_to_train = 1

    else:
        logging.info(f"Starting nested CV with {cv_repetitions_to_train} repetitions of {cv_folds_to_train} folds.")
    # Train model for each repetition (a manner of splitting the folds)
    for repetition in range(cv_repetitions_to_train):
        # Train model for each fold configuration (i.e, one fold is test fold and the rest are train/val folds)
        for fold_index in range(cv_folds_to_train):
            repetition_fold_dir = log_dir / f"repetition_{repetition}" / f"fold_{fold_index}"
            if paired_fold_eval and fold_result_is_valid(repetition_fold_dir):
                logging.info(f"Skipping completed paired fold {repetition}/" f"{fold_index}.")
                continue
            repetition_fold_dir.mkdir(parents=True, exist_ok=True)

            paired_source_dir = source_dir
            if paired_fold_eval:
                paired_source_dir = source_dir.parent.parent / f"repetition_{repetition}" / f"fold_{fold_index}"
                checkpoint_file(paired_source_dir)

            fold_profiler = RuntimeProfiler(profile_interval_seconds, cuda_enabled=not cpu) if profile else None
            preprocess_time = train_time = None
            try:
                if fold_profiler is not None:
                    fold_profiler.start()
                start_time = datetime.now()
                if frequency_data_dirs is None:
                    data, target_transform = preprocess_data(
                        data_dir,
                        seed=seed,
                        debug=debug,
                        load_cache=load_cache,
                        generate_cache=generate_cache,
                        cv_repetitions=cv_repetitions,
                        repetition_index=repetition,
                        train_size=train_size,
                        cv_folds=cv_folds,
                        fold_index=fold_index,
                        pretrained_imputation_model=pretrained_imputation_model,
                        runmode=mode,
                        complete_train=complete_train,
                        target_transform=source_transform,
                        split_manifest_path=repetition_fold_dir / "split_manifest.parquet",
                    )
                else:
                    if mode != RunMode.classification:
                        raise ValueError("Mixed-frequency mode currently supports classification only.")
                    data = preprocess_mixed_frequency_data(
                        frequency_data_dirs,
                        file_names=resolve_gin_value(gin.query_parameter("preprocess.file_names")),
                        preprocessor=resolve_gin_value(gin.query_parameter("preprocess.preprocessor")),
                        use_static=resolve_gin_value(gin.query_parameter("preprocess.use_static")),
                        vars=resolve_gin_value(gin.query_parameter("preprocess.vars")),
                        modality_mapping=_query_gin("preprocess.modality_mapping", {}),
                        selected_modalities=_query_gin("preprocess.selected_modalities", ["all"]),
                        seed=seed,
                        debug=debug,
                        cv_repetitions=cv_repetitions,
                        repetition_index=repetition,
                        train_size=train_size,
                        cv_folds=cv_folds,
                        fold_index=fold_index,
                        label=_query_gin("preprocess.label"),
                        split_manifest_path=repetition_fold_dir / "split_manifest.parquet",
                        include_test_frequency=test_on == "test",
                    )
                    target_transform = None
            except Exception:
                _finish_fold_profile(fold_profiler, repetition_fold_dir / "profile.json")
                raise
            preprocess_time = datetime.now() - start_time
            try:
                start_time = datetime.now()
                train_kwargs = dict(
                    log_dir=repetition_fold_dir,
                    eval_only=eval_only,
                    load_weights=load_weights,
                    source_dir=paired_source_dir,
                    reproducible=reproducible,
                    test_on=test_on,
                    mode=mode,
                    cpu=cpu,
                    verbose=verbose,
                    use_wandb=wandb,
                    train_only=complete_train,
                    target_transform=target_transform,
                    mixed_seed=seed + repetition * 1009 + fold_index * 9176,
                )
                if fold_profiler is not None:
                    train_kwargs["profiler"] = fold_profiler
                agg_loss += train_common(data, **train_kwargs)
            except Exception:
                _finish_fold_profile(
                    fold_profiler,
                    repetition_fold_dir / "profile.json",
                    preprocess_time=preprocess_time,
                )
                raise
            train_time = datetime.now() - start_time
            _finish_fold_profile(
                fold_profiler,
                repetition_fold_dir / "profile.json",
                preprocess_time=preprocess_time,
                procedure_time=train_time,
            )

            log_full_line(
                f"FINISHED FOLD {fold_index}| PREPROCESSING DURATION {preprocess_time}| PROCEDURE DURATION {train_time}",
                level=logging.INFO,
            )
            durations = {
                "preprocessing_duration": preprocess_time,
                "train_duration": train_time,
            }

            with open(repetition_fold_dir / "durations.json", "w") as f:
                json.dump(durations, f, cls=JsonResultLoggingEncoder)
            if wandb:
                wandb_log({"Iteration": repetition * cv_folds_to_train + fold_index})
            if repetition * cv_folds_to_train + fold_index > 1:
                try:
                    aggregate_results(log_dir)
                except Exception as e:
                    logging.error(f"Failed to aggregate results: {e}")
        log_full_line(
            f"FINISHED CV REPETITION {repetition}",
            level=logging.INFO,
            char="=",
            num_newlines=3,
        )

    return agg_loss / (cv_repetitions_to_train * cv_folds_to_train)


def _query_gin(name: str, default=None):
    try:
        return resolve_gin_value(gin.query_parameter(name))
    except (KeyError, ValueError):
        return default


def _finish_fold_profile(
    profiler: Optional[RuntimeProfiler],
    path: Path,
    *,
    preprocess_time=None,
    procedure_time=None,
) -> None:
    if profiler is None:
        return
    try:
        profiler.stop()
        timings = {"unit": "seconds"}
        if preprocess_time is not None:
            timings["preprocessing"] = preprocess_time.total_seconds()
        if procedure_time is not None:
            timings["procedure"] = procedure_time.total_seconds()
        profiler.write(path, existing_fold_timings=timings)
    except Exception:
        # Profiling is auxiliary and must not hide a training or preprocessing error.
        logging.warning("Failed to finalize profiling output at %s", path, exc_info=True)
