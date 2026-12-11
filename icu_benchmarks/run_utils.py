import importlib
import sys
import warnings
from math import sqrt

import gin
import torch
import json
from argparse import ArgumentParser, BooleanOptionalAction as BOA, Namespace
from collections.abc import Sequence
from datetime import datetime, timedelta
import logging
from pathlib import Path
import scipy.stats as stats
import shutil
from statistics import mean, pstdev
from icu_benchmarks.models.utils import JsonResultLoggingEncoder
from icu_benchmarks.wandb_utils import wandb_log
import polars as pl


def build_parser() -> ArgumentParser:
    """Builds an ArgumentParser for the command line.

    Returns:
        The configured ArgumentParser.
    """
    parser = ArgumentParser(description="Framework for benchmarking ML/DL models on ICU data")

    parser.add_argument(
        "command",
        nargs="?",
        choices=["train", "evaluate"],
        default="train",
        help="Train a model (default), or evaluate a model from --source-dir (same as --eval).",
    )
    parser.add_argument(
        "-d",
        "--data-dir",
        required=True,
        type=Path,
        help="Path to the parquet data directory.",
    )
    parser.add_argument(
        "-t",
        "--task",
        default="BinaryClassification",
        required=True,
        help="Name of the task gin.",
    )
    parser.add_argument("-n", "--name", help="Name of the (target) dataset.")
    parser.add_argument("-tn", "--task-name", help="Name of the task, used for naming experiments.")
    parser.add_argument("-m", "--model", default="LGBMClassifier", help="Name of the model gin.")
    parser.add_argument("-e", "--experiment", help="Name of the experiment gin.")
    parser.add_argument(
        "-l",
        "--log-dir",
        default=Path("../yaib_logs/"),
        type=Path,
        help="Log directory for model weights.",
    )
    parser.add_argument(
        "-s",
        "--seed",
        default=1234,
        type=int,
        help="Random seed for processing, tuning and training.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        default=False,
        action=BOA,
        help="Set to log verbosely. Disable for clean logs.",
    )
    parser.add_argument("--cpu", default=False, action=BOA, help="Set to use CPU.")
    parser.add_argument("-db", "--debug", default=False, action=BOA, help="Set to load less data.")
    parser.add_argument("--reproducible", default=True, action=BOA, help="Make torch reproducible.")
    parser.add_argument(
        "-lc",
        "--load_cache",
        default=False,
        action=BOA,
        help="Set to load generated data cache.",
    )
    parser.add_argument(
        "-gc",
        "--generate_cache",
        default=False,
        action=BOA,
        help="Set to generate data cache.",
    )
    parser.add_argument("-p", "--preprocessor", type=Path, help="Load custom preprocessor from file.")
    parser.add_argument("-pl", "--plot", action=BOA, help="Generate common plots.")
    parser.add_argument(
        "-wd",
        "--wandb-sweep",
        action="store_true",
        help="Activates wandb hyper parameter sweep.",
    )
    parser.add_argument(
        "-imp",
        "--pretrained-imputation",
        type=str,
        help="Path to pretrained imputation model.",
    )
    parser.add_argument("-hp", "--hyperparams", nargs="+", help="Hyperparameters for model.")
    parser.add_argument("--tune", default=False, action=BOA, help="Find best hyperparameters.")
    parser.add_argument("--hp-checkpoint", type=Path, help="Use previous hyperparameter checkpoint.")
    parser.add_argument("--eval", default=False, action=BOA, help="Only evaluate model, skip training.")
    parser.add_argument(
        "--paired-fold-eval",
        default=False,
        action=BOA,
        help="Evaluate matching source checkpoints over all five repetitions and folds (requires --eval); "
        "mixed-frequency runs accept a training-run root.",
    )
    parser.add_argument(
        "--source-only-paired-eval",
        default=False,
        action=BOA,
        help=(
            "Use source-training-partition-only preprocessing for single-frequency paired transfer; "
            "requires --paired-fold-eval and is separate from historical target-fitted outputs."
        ),
    )
    parser.add_argument(
        "--paired-source-seed",
        type=int,
        help=(
            "Seed assertion for legacy single-frequency paired evaluation. Mixed-frequency paired evaluation "
            "recovers the seed from source split manifests."
        ),
    )
    parser.add_argument(
        "--paired-source-data-dir",
        type=Path,
        help="Processed source outcome-data directory used for legacy paired alignment checks; mixed-frequency "
        "paired evaluation recovers a training view from the source config.",
    )
    parser.add_argument(
        "--paired-run-dir",
        type=Path,
        help="Existing or new paired output directory, used for safe resume.",
    )
    parser.add_argument(
        "--complete-train",
        default=False,
        action=BOA,
        help="Use all data to train model, skip testing.",
    )
    parser.add_argument(
        "-ft",
        "--fine-tune",
        default=None,
        type=int,
        help="Finetune model with amount of train data.",
    )
    parser.add_argument("-sn", "--source-name", type=Path, help="Name of the source dataset.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Directory containing gin and model weights; paired mixed-frequency evaluation accepts the run root "
        "or a legacy repetition_0/fold_0 directory.",
    )
    parser.add_argument(
        "-sa",
        "--samples",
        type=int,
        default=None,
        help="Number of samples to use for evaluation.",
    )
    parser.add_argument(
        "-mo",
        "--modalities",
        nargs="+",
        help="Optional modality selection to use. Specify multiple modalities separated by spaces.",
    )
    parser.add_argument(
        "--label",
        type=str,
        help="Label to use for evaluation in case of multiple labels.",
        default=None,
    )
    parser.add_argument(
        "--split-reference-outcomes-path",
        type=Path,
        default=None,
        help="Target outc.parquet used only to stratify reference-based splits.",
    )
    parser.add_argument(
        "--train-frequency-dirs",
        nargs="+",
        metavar="FREQUENCY=PATH",
        help="Training frequency directories, for example: 1h=PATH 5min=PATH.",
    )
    parser.add_argument(
        "--test-frequency-dir",
        metavar="FREQUENCY=PATH",
        help="Exactly one held-out test frequency directory, for example: 15min=PATH.",
    )
    parser.add_argument(
        "--target-train-frequency-dirs",
        nargs="+",
        metavar="FREQUENCY=PATH",
        help=(
            "Target-hospital training-frequency directories for --cross-hospital-mixed-eval, "
            "for example: 1h=PATH 5min=PATH."
        ),
    )
    parser.add_argument(
        "--cross-hospital-mixed-eval",
        default=False,
        action=BOA,
        help=(
            "Evaluate a mixed-frequency source run on a different hospital using independently reconstructed "
            "target-hospital 5x5 splits. Requires --target-train-frequency-dirs."
        ),
    )
    parser.add_argument(
        "--profile",
        default=False,
        action=BOA,
        help="Record optional per-fold runtime and resource profiling.",
    )
    parser.add_argument(
        "--profile-interval",
        type=float,
        default=0.1,
        help="Process-memory sampling interval in seconds when profiling is enabled.",
    )
    return parser


def parse_args(args: Sequence[str]) -> Namespace:
    """Parses the command line, rejecting unknown arguments; the evaluate command is the same as --eval."""
    parser = build_parser()
    parsed = parser.parse_args(args)
    parsed.eval = parsed.eval or parsed.command == "evaluate"
    if parsed.profile_interval <= 0:
        parser.error("--profile-interval must be positive")
    mixed_paired = parsed.paired_fold_eval and (
        parsed.train_frequency_dirs is not None
        or parsed.target_train_frequency_dirs is not None
        or parsed.test_frequency_dir is not None
    )
    if parsed.train_frequency_dirs is not None or parsed.test_frequency_dir is not None:
        if parsed.train_frequency_dirs is None and not (parsed.paired_fold_eval and parsed.test_frequency_dir is not None):
            parser.error("mixed-frequency mode requires both --train-frequency-dirs and --test-frequency-dir")
        if parsed.train_frequency_dirs is not None:
            parsed.train_frequency_dirs = _parse_frequency_dirs(
                parsed.train_frequency_dirs, parser, "--train-frequency-dirs", minimum=2
            )
        if parsed.test_frequency_dir is None:
            parser.error("mixed-frequency mode requires --test-frequency-dir")
        test_frequency, test_path = _parse_frequency_dir(
            parsed.test_frequency_dir, parser, "--test-frequency-dir"
        )
        if parsed.train_frequency_dirs is not None and test_frequency in parsed.train_frequency_dirs and not mixed_paired:
            parser.error(f"test frequency {test_frequency!r} is also configured as a training frequency")
        if parsed.train_frequency_dirs is not None and test_path in parsed.train_frequency_dirs.values() and not mixed_paired:
            parser.error("training and test frequency paths must be distinct")
        parsed.test_frequency = test_frequency
        parsed.test_frequency_dir = test_path
        if parsed.generate_cache or parsed.load_cache:
            parser.error("mixed-frequency mode does not support preprocessing caches yet")
        if parsed.complete_train:
            parser.error("mixed-frequency mode does not support --complete-train")
        if parsed.split_reference_outcomes_path is not None:
            parser.error("mixed-frequency mode does not support reference-based splitting")
    if parsed.target_train_frequency_dirs is not None:
        if not parsed.cross_hospital_mixed_eval:
            parser.error("--target-train-frequency-dirs requires --cross-hospital-mixed-eval")
        parsed.target_train_frequency_dirs = _parse_frequency_dirs(
            parsed.target_train_frequency_dirs, parser, "--target-train-frequency-dirs", minimum=2
        )
    if parsed.cross_hospital_mixed_eval:
        if not parsed.paired_fold_eval:
            parser.error("--cross-hospital-mixed-eval requires --paired-fold-eval")
        if parsed.train_frequency_dirs is not None:
            parser.error(
                "cross-hospital mixed evaluation uses --target-train-frequency-dirs; "
                "do not pass --train-frequency-dirs"
            )
        if parsed.target_train_frequency_dirs is None or parsed.test_frequency_dir is None:
            parser.error(
                "cross-hospital mixed evaluation requires --target-train-frequency-dirs and --test-frequency-dir"
            )
    elif parsed.target_train_frequency_dirs is not None:
        parser.error("--target-train-frequency-dirs requires --cross-hospital-mixed-eval")
    if parsed.source_only_paired_eval and (not parsed.paired_fold_eval or mixed_paired):
        parser.error("--source-only-paired-eval requires non-mixed --paired-fold-eval")
    paired_options_used = any(
        value is not None
        for value in (
            parsed.paired_source_seed,
            parsed.paired_source_data_dir,
            parsed.paired_run_dir,
            parsed.target_train_frequency_dirs,
        )
    ) or parsed.source_only_paired_eval
    if parsed.paired_fold_eval:
        if not parsed.eval:
            parser.error("--paired-fold-eval requires --eval or the evaluate command")
        if parsed.fine_tune is not None or parsed.complete_train or parsed.samples is not None:
            parser.error("--paired-fold-eval cannot be combined with fine-tuning, complete training, or --samples")
        if parsed.source_dir is None:
            parser.error("paired evaluation requires --source-dir")
        if mixed_paired:
            if parsed.paired_source_seed is not None:
                parser.error("--paired-source-seed is not supported for manifest-based mixed-frequency evaluation")
        else:
            if parsed.source_name is None:
                parser.error("paired evaluation requires --source-name")
            if parsed.paired_source_seed is None:
                parser.error("paired evaluation requires --paired-source-seed")
            if parsed.seed != parsed.paired_source_seed:
                parser.error("--seed must equal --paired-source-seed for paired evaluation")
            if parsed.paired_source_data_dir is None:
                parser.error("paired evaluation requires --paired-source-data-dir")
    elif paired_options_used:
        parser.error("paired evaluation options require --paired-fold-eval")
    return parsed


def _parse_frequency_dirs(
    values: Sequence[str], parser: ArgumentParser, option_name: str, *, minimum: int = 1
) -> dict[str, Path]:
    result = {}
    resolved_paths = {}
    for value in values:
        frequency, resolved_path = _parse_frequency_dir(value, parser, option_name)
        if frequency in result:
            parser.error(f"duplicate frequency {frequency!r} in {option_name}")
        if resolved_path in resolved_paths:
            parser.error(f"frequency paths must be distinct: {frequency!r} and {resolved_paths[resolved_path]!r}")
        resolved_paths[resolved_path] = frequency
        result[frequency] = resolved_path
    if len(result) < minimum:
        parser.error(f"{option_name} requires at least {minimum} distinct frequency directories")
    return result


def _parse_frequency_dir(value: str, parser: ArgumentParser, option_name: str) -> tuple[str, Path]:
    if "=" not in value:
        parser.error(f"invalid {option_name} value {value!r}; expected FREQUENCY=PATH")
    frequency, path = value.split("=", 1)
    frequency = frequency.strip()
    path = path.strip()
    if not frequency or "=" in frequency:
        parser.error(f"invalid frequency label in {option_name}: {value!r}")
    if not path:
        parser.error(f"invalid directory path in {option_name}: {value!r}")
    resolved_path = Path(path).expanduser().resolve()
    if not resolved_path.is_dir():
        parser.error(f"frequency directory does not exist or is not a directory: {resolved_path}")
    return frequency, resolved_path


def create_run_dir(log_dir: Path, randomly_searched_params: str = None) -> Path:
    """Creates a log directory with the current time as name.

    Also creates a file in the log directory, if any parameters were randomly searched.
    The filename contains the fixed hyperparameters to check against in future runs.

    Args:
        log_dir: Parent directory to create run directory in.
        randomly_searched_params: String representing the randomly searched params.

    Returns:
        Path to the created run log directory.
    """
    log_dir_run = log_dir / str(datetime.now().strftime("%Y-%m-%dT%H-%M-%S"))
    while log_dir_run.exists():
        log_dir_run = log_dir / str(datetime.now().strftime("%Y-%m-%dT%H-%M-%S.%f"))
    log_dir_run.mkdir(parents=True)
    if randomly_searched_params:
        (log_dir_run / randomly_searched_params).touch()
    return log_dir_run


def import_preprocessor(preprocessor_path: str):
    # Import custom supplied preprocessor
    log_full_line(f"Importing custom preprocessor from {preprocessor_path}.", logging.INFO)
    try:
        spec = importlib.util.spec_from_file_location("CustomPreprocessor", preprocessor_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["preprocessor"] = module
        spec.loader.exec_module(module)
        gin.bind_parameter("preprocess.preprocessor", module.CustomPreprocessor)
    except Exception as e:
        logging.error(f"Could not import custom preprocessor from {preprocessor_path}: {e}")


def aggregate_results(log_dir: Path, execution_time: timedelta = None):
    """Aggregates results from all folds and writes to JSON file.

    Args:
        log_dir: Path to the log directory.
        execution_time: Overall execution time.
    """
    aggregated = {}
    shap_values_test = []
    for repetition in log_dir.iterdir():
        # Historical source-only runs keep reconstructed manifests beside the
        # five evaluation repetitions; they are provenance, not fold output.
        if repetition.is_dir() and repetition.name != "reconstructed_source_splits":
            aggregated[repetition.name] = {}
            for fold_iter in repetition.iterdir():
                aggregated[repetition.name][fold_iter.name] = {}
                if (fold_iter / "test_metrics.json").is_file():
                    with open(fold_iter / "test_metrics.json", "r") as f:
                        result = json.load(f)
                        aggregated[repetition.name][fold_iter.name].update(result)
                elif (fold_iter / "val_metrics.csv").is_file():
                    with open(fold_iter / "val_metrics.csv", "r") as f:
                        result = json.load(f)
                        aggregated[repetition.name][fold_iter.name].update(result)
                # Add durations to metrics
                if (fold_iter / "durations.json").is_file():
                    with open(fold_iter / "durations.json", "r") as f:
                        result = json.load(f)
                        aggregated[repetition.name][fold_iter.name].update(result)
                if (fold_iter / "test_shap_values.parquet").is_file():
                    shap_values_test.append(pl.read_parquet(fold_iter / "test_shap_values.parquet"))

    if shap_values_test:
        shap_values = pl.concat(shap_values_test)
        shap_values.write_parquet(log_dir / "aggregated_shap_values.parquet")

    try:
        shap_values = pl.concat(shap_values_test)
        shap_values.write_parquet(log_dir / "aggregated_shap_values.parquet")
    except Exception as e:
        logging.error(f"Error aggregating or writing SHAP values: {e}")
    # Aggregate results per metric
    list_scores = {}
    for repetition, folds in aggregated.items():
        for fold, result in folds.items():
            for metric, score in result.items():
                if isinstance(score, (float, int)):
                    list_scores[metric] = list_scores.setdefault(metric, [])
                    list_scores[metric].append(score)

    # Compute statistical metric over aggregated results
    averaged_scores = {metric: (mean(list)) for metric, list in list_scores.items()}

    # Calculate the population standard deviation over aggregated results over folds/iterations
    # Divide by sqrt(n) to get standard deviation.
    std_scores = {metric: (pstdev(list) / sqrt(len(list))) for metric, list in list_scores.items()}

    confidence_interval = {
        metric: (stats.t.interval(0.95, len(list) - 1, loc=mean(list), scale=stats.sem(list)))
        for metric, list in list_scores.items()
    }

    accumulated_metrics = {
        "avg": averaged_scores,
        "std": std_scores,
        "CI_0.95": confidence_interval,
        "execution_time": execution_time.total_seconds() if execution_time is not None else 0.0,
    }

    with open(log_dir / "aggregated_test_metrics.json", "w") as f:
        json.dump(aggregated, f, cls=JsonResultLoggingEncoder)

    with open(log_dir / "accumulated_test_metrics.json", "w") as f:
        json.dump(accumulated_metrics, f, cls=JsonResultLoggingEncoder)

    logging.info(f"Accumulated results: {accumulated_metrics}")

    wandb_log(json.loads(json.dumps(accumulated_metrics, cls=JsonResultLoggingEncoder)))


def name_datasets(train="default", val="default", test="default"):
    """Names the datasets for logging (optional)."""
    gin.bind_parameter("train_common.dataset_names", {"train": train, "val": val, "test": test})


def log_full_line(msg: str, level: int = logging.INFO, char: str = "-", num_newlines: int = 0):
    """Logs a full line of a given character with a message centered.

    Args:
        msg: Message to log.
        level: Logging level.
        char: Character to use for the line.
        num_newlines: Number of newlines to append.
    """
    terminal_size = shutil.get_terminal_size((80, 20))
    reserved_chars = len(logging.getLevelName(level)) + 28
    logging.log(
        level,
        "{0:{char}^{width}}{1}".format(
            msg,
            "\n" * num_newlines,
            char=char,
            width=terminal_size.columns - reserved_chars,
        ),
    )


def load_pretrained_imputation_model(use_pretrained_imputation):
    """Loads a pretrained imputation model.

    Args:
        use_pretrained_imputation: Path to the pretrained imputation model.
    """
    if use_pretrained_imputation is not None and not Path(use_pretrained_imputation).exists():
        logging.warning("The specified pretrained imputation model does not exist.")
        use_pretrained_imputation = None

    if use_pretrained_imputation is not None:
        logging.info("Using pretrained imputation from" + str(use_pretrained_imputation))
        pretrained_imputation_model_checkpoint = torch.load(use_pretrained_imputation, map_location=torch.device("cpu"))
        if isinstance(pretrained_imputation_model_checkpoint, dict):
            imputation_model_class = pretrained_imputation_model_checkpoint["class"]
            pretrained_imputation_model = imputation_model_class(**pretrained_imputation_model_checkpoint["hyper_parameters"])
            pretrained_imputation_model.set_trained_columns(pretrained_imputation_model_checkpoint["trained_columns"])
            pretrained_imputation_model.load_state_dict(pretrained_imputation_model_checkpoint["state_dict"])
        else:
            pretrained_imputation_model = pretrained_imputation_model_checkpoint
        pretrained_imputation_model = pretrained_imputation_model.to("cuda" if torch.cuda.is_available() else "cpu")
        try:
            logging.info(f"imputation model device: {next(pretrained_imputation_model.parameters()).device}")
            pretrained_imputation_model.device = next(pretrained_imputation_model.parameters()).device
        except Exception as e:
            logging.debug(f"Could not set device of imputation model: {e}")
    else:
        pretrained_imputation_model = None

    return pretrained_imputation_model


def setup_logging(date_format, log_format, verbose):
    """
    Set up all loggers to use the same format and date format.

    Args:
        date_format: Format for the date.
        log_format: Format for the log.
        verbose: Whether to log debug messages.
    """
    logging.basicConfig(format=log_format, datefmt=date_format)
    loggers = ["pytorch_lightning", "lightning_fabric"]
    for logger in loggers:
        logging.getLogger(logger).handlers[0].setFormatter(logging.Formatter(log_format, datefmt=date_format))

    if not verbose:
        logging.getLogger().setLevel(logging.INFO)
        for logger in loggers:
            logging.getLogger(logger).setLevel(logging.INFO)
        warnings.filterwarnings("ignore")
    else:
        logging.getLogger().setLevel(logging.DEBUG)
        for logger in loggers:
            logging.getLogger(logger).setLevel(logging.DEBUG)
        warnings.filterwarnings("default")


def get_config_files(config_dir: Path):
    """
    Get all task and model config files in the specified directory.
    Args:
        config_dir: Name of the directory containing the config gin files.

    Returns:
        tasks: List of task names
        models: List of model names
    """
    try:
        tasks = list((config_dir / "tasks").glob("*"))
        models = list((config_dir / "prediction_models").glob("*"))
        tasks = [task.stem for task in tasks if task.is_file()]
        models = [model.stem for model in models if model.is_file()]
    except Exception as e:
        logging.error(f"Error retrieving config files: {e}")
        return [], []
    if "common" in tasks:
        tasks.remove("common")
    if "common" in models:
        models.remove("common")
    logging.info(f"Found tasks: {tasks}")
    logging.info(f"Found models: {models}")
    return tasks, models
