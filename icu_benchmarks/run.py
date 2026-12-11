"""Main module."""

from datetime import datetime
import gin
import logging
import sys
from pathlib import Path
import torch.cuda
from icu_benchmarks.wandb_utils import (
    update_wandb_config,
    apply_wandb_sweep,
    set_wandb_experiment_name,
)
from icu_benchmarks.tuning.hyperparameters import choose_and_bind_hyperparameters_optuna
from scripts.plotting.utils import plot_aggregated_results
from icu_benchmarks.cross_validation import execute_repeated_cv
from icu_benchmarks.paired_inference import (
    prepare_paired_run,
    resolve_gin_value,
    validate_alignment,
    validate_completed_paired_run,
    validate_source_run,
    mark_paired_complete,
    source_run_from_dir,
    recover_mixed_source_seed,
    validate_cross_hospital_metadata,
    validate_mixed_target_frequency_views,
    source_preprocessing_input_fingerprint,
    finalize_cross_hospital_metadata,
    validate_mixed_source_manifests,
    materialize_source_split_manifests,
)
from icu_benchmarks.run_utils import (
    parse_args,
    create_run_dir,
    aggregate_results,
    log_full_line,
    load_pretrained_imputation_model,
    setup_logging,
    import_preprocessor,
    name_datasets,
    get_config_files,
)
from icu_benchmarks.constants import RunMode


@gin.configurable("Run")
def get_mode(mode: gin.REQUIRED):
    # Check if enum is mode.
    assert RunMode(mode)
    return RunMode(mode)


def _configured_split_reference() -> object:
    try:
        return resolve_gin_value(gin.query_parameter("preprocess.split_reference_outcomes_path"))
    except (KeyError, ValueError):
        return None


def _configured_mixed_frequency_assignments() -> object:
    try:
        train_dirs = resolve_gin_value(gin.query_parameter("execute_repeated_cv.train_frequency_dirs"))
        test_frequency = resolve_gin_value(gin.query_parameter("execute_repeated_cv.test_frequency"))
        test_dir = resolve_gin_value(gin.query_parameter("execute_repeated_cv.test_frequency_dir"))
    except (KeyError, ValueError):
        # Preserve evaluation of legacy runs whose train_config.gin predates the
        # explicit train/test assignment interface.
        try:
            legacy = resolve_gin_value(gin.query_parameter("execute_repeated_cv.frequency_data_dirs"))
        except (KeyError, ValueError):
            return None
        if isinstance(legacy, dict) and set(legacy) == {"1h", "5min", "15min"}:
            return ({"1h": legacy["1h"], "5min": legacy["5min"]}, "15min", legacy["15min"])
        return None
    if not isinstance(train_dirs, dict) or not isinstance(test_frequency, str) or test_dir is None:
        return None
    return train_dirs, test_frequency, test_dir


def _apply_target_split_reference(args, source_config_loaded: bool) -> None:
    """Apply the target reference after all source/model Gin config has been parsed."""
    if args.split_reference_outcomes_path is not None:
        gin.bind_parameter(
            "preprocess.split_reference_outcomes_path",
            str(args.split_reference_outcomes_path.expanduser().resolve()),
        )

    effective_reference = _configured_split_reference()
    if getattr(args, "train_frequency_dirs", None) is not None and effective_reference is not None:
        raise ValueError("mixed-frequency mode cannot silently ignore reference-based splitting")
    if args.paired_fold_eval and effective_reference is not None:
        raise ValueError(
            "--paired-fold-eval cannot be combined with reference-based splitting; "
            "paired evaluation requires its existing default split-alignment protocol"
        )
    if source_config_loaded and args.split_reference_outcomes_path is None and effective_reference is not None:
        raise ValueError(
            "The source train_config.gin contains preprocess.split_reference_outcomes_path; "
            "provide --split-reference-outcomes-path for the target dataset"
        )


def _bind_mixed_frequency_assignments(
    args,
    source_config_loaded: bool = False,
    paired_fold_eval: bool = False,
    cross_hospital_mixed_eval: bool = False,
) -> bool:
    configured = _configured_mixed_frequency_assignments()
    if source_config_loaded and paired_fold_eval and (
        args.train_frequency_dirs is not None
        or getattr(args, "target_train_frequency_dirs", None) is not None
        or args.test_frequency_dir is not None
    ):
        if configured is None:
            raise ValueError("Mixed-frequency paired evaluation requires mixed-frequency assignments in the source config")
        source_train_dirs, _, _ = configured
        if cross_hospital_mixed_eval:
            target_train_dirs = getattr(args, "target_train_frequency_dirs", None)
            if target_train_dirs is None:
                raise ValueError("Cross-hospital mixed evaluation requires target training-frequency directories")
            if set(target_train_dirs) != set(source_train_dirs):
                raise ValueError(
                    "Target training-frequency assignments must use the same frequency keys as the source run"
                )
        elif getattr(args, "target_train_frequency_dirs", None) is not None:
            raise ValueError("Target training-frequency directories require cross-hospital mixed evaluation")
        else:
            target_train_dirs = args.train_frequency_dirs or source_train_dirs
            if args.train_frequency_dirs is not None:
                requested = {key: str(path.expanduser().resolve()) for key, path in args.train_frequency_dirs.items()}
                configured_paths = {key: str(Path(path).expanduser().resolve()) for key, path in source_train_dirs.items()}
                if requested != configured_paths:
                    raise ValueError("Paired evaluation cannot change the source training-frequency assignments")
        if args.test_frequency_dir is None:
            raise ValueError("Mixed-frequency paired evaluation requires --test-frequency-dir")
        if args.paired_source_seed is not None:
            raise ValueError("--paired-source-seed is not supported for manifest-based mixed-frequency evaluation")
        validate_mixed_source_manifests(args.source_dir)
        if args.source_name is None:
            args.source_name = Path(next(iter(source_train_dirs.values()))).name
        gin.bind_parameter("execute_repeated_cv.train_frequency_dirs", target_train_dirs)
        gin.bind_parameter("execute_repeated_cv.test_frequency", args.test_frequency)
        gin.bind_parameter("execute_repeated_cv.test_frequency_dir", str(args.test_frequency_dir))
        return True
    if source_config_loaded and configured is not None and args.train_frequency_dirs is None:
        raise ValueError(
            "The source train_config.gin contains mixed-frequency assignments; "
            "provide --train-frequency-dirs and --test-frequency-dir for the target dataset"
        )
    if args.train_frequency_dirs is not None:
        gin.bind_parameter(
            "execute_repeated_cv.train_frequency_dirs",
            {frequency: str(path.expanduser().resolve()) for frequency, path in args.train_frequency_dirs.items()},
        )
        gin.bind_parameter("execute_repeated_cv.test_frequency", args.test_frequency)
        gin.bind_parameter("execute_repeated_cv.test_frequency_dir", str(args.test_frequency_dir))
    return False


def main(my_args=tuple(sys.argv[1:])):
    args = parse_args(my_args)
    # Set arguments for wandb sweep
    if args.wandb_sweep:
        args = apply_wandb_sweep(args)
        set_wandb_experiment_name(args, "run")
    # Initialize loggers
    log_format = "%(asctime)s - %(levelname)s - %(name)s : %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    verbose = args.verbose
    setup_logging(date_format, log_format, verbose)
    # Get arguments
    data_dir = Path(args.data_dir)
    target_name = args.name
    task = args.task
    model = args.model
    reproducible = args.reproducible
    evaluate = args.eval
    experiment = args.experiment
    source_dir = args.source_dir
    source_mixed_frequency_dirs = None
    paired_fold_eval = args.paired_fold_eval
    source_only_paired_eval = args.source_only_paired_eval
    if paired_fold_eval and args.source_name is None and args.test_frequency_dir is not None:
        source_run = source_run_from_dir(source_dir)
        if len(source_run.parents) > 2 and source_run.parents[1].name in {args.task, args.task_name}:
            args.source_name = source_run.parents[2].name
    modalities = args.modalities
    if modalities:
        logging.debug(f"Binding modalities: {modalities}")
        gin.bind_parameter("preprocess.selected_modalities", modalities)
    if args.label:
        logging.debug(f"Binding label: {args.label}")
        gin.bind_parameter("preprocess.label", args.label)
    tasks, models = get_config_files(Path("configs"))
    if task not in tasks or model not in models:
        raise ValueError(
            f"Invalid task or model. Task: {task} {'not ' if task not in tasks else ''} found. "
            f"Model: {model} {'not ' if model not in models else ''}found."
        )
    # Load task config
    gin.parse_config_file(f"configs/tasks/{task}.gin")
    mode = get_mode()

    # Set experiment name
    if target_name is None:
        target_name = data_dir.name
    logging.info(f"Running experiment {target_name}.")
    logging.info(f"Task mode: {mode}.")

    # Set train size to fine tune size if fine tune is set, else use custom train size
    train_size = args.fine_tune if args.fine_tune is not None else args.samples if args.samples is not None else None
    # Whether to load weights from a previous run
    load_weights = evaluate or args.fine_tune is not None

    pretrained_imputation_model = load_pretrained_imputation_model(args.pretrained_imputation)
    # Log imputation model to wandb
    update_wandb_config(
        {
            "pretrained_imputation_model": (
                pretrained_imputation_model.__class__.__name__ if pretrained_imputation_model is not None else "None"
            )
        }
    )

    log_dir_name = args.log_dir / target_name
    log_dir = (
        (log_dir_name / experiment)
        if experiment
        else (log_dir_name / (args.task_name if args.task_name is not None else args.task) / model)
    )
    log_full_line(f"Logging to {log_dir}.", logging.INFO)

    # Check cuda availability
    if torch.cuda.is_available():
        for gpu_idx in range(0, torch.cuda.device_count()):
            log_full_line(
                f"Available GPU {gpu_idx}: {torch.cuda.get_device_name(gpu_idx)}",
                level=logging.INFO,
            )
    else:
        log_full_line(
            "No GPUs available: please check your device and Torch,Cuda installation if unintended.",
            level=logging.WARNING,
        )

    if args.preprocessor:
        import_preprocessor(args.preprocessor)

    # Load pretrained model in evaluate mode or when finetuning
    if load_weights:
        if args.source_dir is None:
            raise ValueError("Please specify a source directory when evaluating or fine-tuning.")
        log_dir /= f"_from_{args.source_name}"
        name_datasets(args.source_name, args.source_name, args.name)
        if args.fine_tune:
            log_dir /= f"fine_tune_{args.fine_tune}"
            name_datasets(args.name, args.name, args.name)
        source_dir = args.source_dir
        logging.info(f"Will load weights from {source_dir} and bind train gin-config. Note: this might override your config.")
        source_config_dir = source_dir
        if paired_fold_eval:
            source_config_dir = source_run_from_dir(source_dir) / "repetition_0" / "fold_0"
        gin.parse_config_file(source_config_dir / "train_config.gin")
        _apply_target_split_reference(args, source_config_loaded=True)
        source_split_train_size = train_size
        if source_only_paired_eval and source_split_train_size is None:
            try:
                source_split_train_size = resolve_gin_value(gin.query_parameter("execute_repeated_cv.train_size"))
            except (KeyError, ValueError):
                source_split_train_size = None
        source_split_debug = args.debug
        if source_only_paired_eval:
            try:
                configured_debug = resolve_gin_value(gin.query_parameter("execute_repeated_cv.debug"))
                if configured_debug is not None:
                    source_split_debug = bool(configured_debug)
            except (KeyError, ValueError):
                pass
        source_configured_mixed = _configured_mixed_frequency_assignments()
        mixed_paired = _bind_mixed_frequency_assignments(
            args,
            source_config_loaded=True,
            paired_fold_eval=paired_fold_eval,
            cross_hospital_mixed_eval=args.cross_hospital_mixed_eval,
        )
        if paired_fold_eval:
            source_run, source_checkpoints = validate_source_run(source_dir)
            file_names = resolve_gin_value(gin.query_parameter("preprocess.file_names"))
            vars = resolve_gin_value(gin.query_parameter("preprocess.vars"))
            if mixed_paired:
                configured = source_configured_mixed or _configured_mixed_frequency_assignments()
                source_train_dirs = {
                    key: Path(value) for key, value in configured[0].items()
                }
                source_mixed_frequency_dirs = source_train_dirs
                source_data_dir = Path(next(iter(source_train_dirs.values())))
                target_data_dir = args.test_frequency_dir
                paired_source_frequency_dirs = source_train_dirs
                paired_target_frequency = args.test_frequency
                if args.cross_hospital_mixed_eval:
                    _, target_split_seed = recover_mixed_source_seed(source_dir)
                    target_train_frequency_dirs = args.target_train_frequency_dirs
                    target_frequency_view_fingerprint = validate_mixed_target_frequency_views(
                        target_train_frequency_dirs,
                        args.test_frequency,
                        args.test_frequency_dir,
                        file_names,
                        vars,
                    )
                    source_preprocessing_fingerprint = source_preprocessing_input_fingerprint(
                        source_train_dirs, file_names
                    )
                else:
                    target_split_seed = None
                    target_train_frequency_dirs = None
                    target_frequency_view_fingerprint = None
                    source_preprocessing_fingerprint = None
            else:
                source_data_dir = args.paired_source_data_dir
                target_data_dir = data_dir
                paired_source_seed = args.paired_source_seed
                paired_source_frequency_dirs = None
                paired_target_frequency = None
                target_split_seed = None
                target_train_frequency_dirs = None
                target_frequency_view_fingerprint = None
                if source_only_paired_eval:
                    target_split_seed = paired_source_seed
                    target_frequency_view_fingerprint = source_preprocessing_input_fingerprint(
                        {"target": target_data_dir}, file_names
                    )
                    source_preprocessing_fingerprint = source_preprocessing_input_fingerprint(
                        {"source": source_data_dir}, file_names
                    )
            if not mixed_paired:
                validate_alignment(
                    source_data_dir,
                    target_data_dir,
                    str(args.source_name),
                    str(target_name),
                    paired_source_seed,
                    file_names,
                    vars,
                )
            paired_parent = log_dir / ("paired_5x5_manifest" if mixed_paired else "paired_5x5") / source_run.name
            run_dir = args.paired_run_dir or paired_parent
            source_manifest_dir = None
            source_manifest_mode = "original"
            if source_only_paired_eval:
                source_manifest_dir, source_manifest_mode, validated_seed = materialize_source_split_manifests(
                    source_run,
                    run_dir,
                    source_data_dir,
                    seed=target_split_seed,
                    file_names=file_names,
                    vars=vars,
                    train_size=source_split_train_size,
                    debug=source_split_debug,
                )
                if validated_seed != target_split_seed:
                    raise ValueError("Historical source split reconstruction did not establish the supplied seed")
            paired_metadata = {}
            if mixed_paired:
                paired_metadata = {
                    "source_seed_status": (
                        "manifest_based; recovered source seed used for target-hospital splits"
                        if args.cross_hospital_mixed_eval
                        else "manifest_based; seed not used for patient membership"
                    ),
                    "train_frequency_dirs": paired_source_frequency_dirs,
                    "target_frequency": paired_target_frequency,
                    "manifest_based": True,
                }
            else:
                if not source_only_paired_eval:
                    target_split_seed = None
                if source_only_paired_eval:
                    paired_metadata = {
                        "source_seed_status": (
                            "manifest_based; recovered from saved source manifests"
                            if source_manifest_mode == "original"
                            else (
                                "user-asserted; source manifests reconstructed consistently "
                                "from the supplied seed and source cohort; not independently verified"
                            )
                        ),
                        "manifest_based": True,
                    }
            prepare_kwargs = dict(paired_metadata)
            if args.cross_hospital_mixed_eval:
                prepare_kwargs.update(
                    {
                        "cross_hospital_mixed_eval": True,
                        "target_train_frequency_dirs": target_train_frequency_dirs,
                        "target_split_seed": target_split_seed,
                        "target_frequency_view_fingerprint": target_frequency_view_fingerprint,
                        "source_preprocessing_input_fingerprint": source_preprocessing_fingerprint,
                    }
                )
            if source_only_paired_eval:
                prepare_kwargs.update(
                    {
                        "source_only_paired_eval": True,
                        "target_split_seed": target_split_seed,
                        "target_frequency_view_fingerprint": target_frequency_view_fingerprint,
                        "source_preprocessing_input_fingerprint": source_preprocessing_fingerprint,
                        "source_manifest_dir": source_manifest_dir,
                        "source_manifest_mode": source_manifest_mode,
                    }
                )
            prepare_paired_run(
                run_dir,
                source_run,
                source_checkpoints,
                str(args.source_name),
                str(target_name),
                model,
                args.seed,
                source_data_dir,
                target_data_dir,
                **prepare_kwargs,
            )
            if args.cross_hospital_mixed_eval:
                validate_cross_hospital_metadata(
                    run_dir,
                    target_split_seed=target_split_seed,
                    target_frequency_view_fingerprint=target_frequency_view_fingerprint,
                )
            if source_only_paired_eval:
                validate_cross_hospital_metadata(
                    run_dir,
                    target_split_seed=target_split_seed,
                    target_frequency_view_fingerprint=target_frequency_view_fingerprint,
                    source_only=True,
                )
        else:
            run_dir = create_run_dir(log_dir)
    elif args.samples and args.source_dir is not None:  # Train model with limited samples and bind existing config
        logging.info("Binding train gin-config. Note: this might override your config.")
        gin.parse_config_file(args.source_dir / "train_config.gin")
        _apply_target_split_reference(args, source_config_loaded=True)
        _bind_mixed_frequency_assignments(args, source_config_loaded=True)
        log_dir /= f"samples_{args.samples}"
        name_datasets(args.name, args.name, args.name)
        run_dir = create_run_dir(log_dir)
    else:
        # Normal train and evaluate
        name_datasets(args.name, args.name, args.name)
        hp_checkpoint = log_dir / args.hp_checkpoint if args.hp_checkpoint else None
        model_path = (
            Path("configs") / ("imputation_models" if mode == RunMode.imputation else "prediction_models") / f"{model}.gin"
        )
        gin_config_files = (
            [Path(f"configs/experiments/{args.experiment}.gin")]
            if args.experiment
            else [model_path, Path(f"configs/tasks/{task}.gin")]
        )
        gin.parse_config_files_and_bindings(gin_config_files, args.hyperparams, finalize_config=False)
        _apply_target_split_reference(args, source_config_loaded=False)
        _bind_mixed_frequency_assignments(args)
        log_full_line(f"Data directory: {data_dir.resolve()}", level=logging.INFO)
        run_dir = create_run_dir(log_dir)
        choose_and_bind_hyperparameters_optuna(
            do_tune=args.tune,
            data_dir=data_dir,
            log_dir=run_dir,
            seed=args.seed,
            run_mode=mode,
            checkpoint=hp_checkpoint,
            debug=args.debug,
            generate_cache=args.generate_cache,
            load_cache=args.load_cache,
            verbose=verbose,
            wandb=args.wandb_sweep,
        )

    log_full_line(f"Logging to {run_dir.resolve()}", level=logging.INFO)
    if evaluate:
        mode_string = "STARTING EVALUATION"
    elif args.fine_tune:
        mode_string = "STARTING FINE TUNING"
    else:
        mode_string = "STARTING TRAINING"
    log_full_line(mode_string, level=logging.INFO, char="=", num_newlines=3)

    start_time = datetime.now()
    execute_repeated_cv(
        data_dir,
        run_dir,
        args.seed,
        eval_only=evaluate,
        train_size=train_size,
        load_weights=load_weights,
        source_dir=source_dir,
        reproducible=reproducible,
        debug=args.debug,
        verbose=args.verbose,
        load_cache=args.load_cache,
        generate_cache=args.generate_cache,
        mode=mode,
        pretrained_imputation_model=pretrained_imputation_model,
        cpu=args.cpu,
        wandb=args.wandb_sweep,
        complete_train=args.complete_train,
        paired_fold_eval=paired_fold_eval,
        source_only_paired_eval=source_only_paired_eval,
        cross_hospital_mixed_eval=args.cross_hospital_mixed_eval,
        target_split_seed=target_split_seed if paired_fold_eval and (mixed_paired or source_only_paired_eval) else None,
        source_data_dir=source_data_dir if paired_fold_eval and source_only_paired_eval else None,
        source_manifest_dir=source_manifest_dir if paired_fold_eval and source_only_paired_eval else None,
        source_train_frequency_dirs=source_mixed_frequency_dirs,
        profile=args.profile,
        profile_interval_seconds=args.profile_interval,
    )

    log_full_line("FINISHED TRAINING", level=logging.INFO, char="=", num_newlines=3)
    execution_time = datetime.now() - start_time
    log_full_line(f"DURATION: {execution_time}", level=logging.INFO, char="")
    try:
        if paired_fold_eval:
            # Fold validation happens before regeneration; aggregate validation
            # below confirms the newly written files without rerunning valid folds.
            validate_completed_paired_run(run_dir, require_aggregates=False)
        aggregate_results(run_dir, execution_time)
        if paired_fold_eval:
            validate_completed_paired_run(run_dir, require_aggregates=True)
            if args.cross_hospital_mixed_eval:
                finalize_cross_hospital_metadata(run_dir, target_split_seed=target_split_seed)
            if source_only_paired_eval:
                finalize_cross_hospital_metadata(run_dir, target_split_seed=target_split_seed, source_only=True)
            mark_paired_complete(run_dir)
    except Exception as e:
        if paired_fold_eval:
            raise
        logging.error(f"Failed to aggregate results: {e}")
        logging.debug("Error details:", exc_info=True)
    if args.plot:
        plot_aggregated_results(run_dir, "aggregated_test_metrics.json")


if __name__ == "__main__":
    main()
