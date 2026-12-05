import json
import functools
import gin
import logging
import sqlite3
from logging import NOTSET
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from skopt import gp_minimize
import tempfile
import optuna
from optuna.integration.wandb import WeightsAndBiasesCallback
from icu_benchmarks.models.utils import JsonResultLoggingEncoder, log_table_row, Align
from icu_benchmarks.cross_validation import execute_repeated_cv
from icu_benchmarks.run_utils import log_full_line
from icu_benchmarks.tuning.gin_utils import get_gin_hyperparameters, bind_gin_params
from icu_benchmarks.constants import RunMode
from icu_benchmarks.wandb_utils import wandb_log
from optuna.visualization import plot_param_importances, plot_optimization_history

TUNE = 25
logging.addLevelName(25, "TUNE")


def _write_tuning_metadata(log_dir, metadata):
    path = Path(log_dir) / "tuning_metadata.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True))
    temporary.replace(path)


def _configured_tuning_budget():
    try:
        value = gin.query_parameter("tune_hyperparameters.n_calls")
        return int(value) if value is not gin.REQUIRED else None
    except (KeyError, TypeError, ValueError):
        return None


def _decode_optuna_value(value):
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return value


def _study_summary(path):
    if path is None or not Path(path).is_file():
        return {"available": False, "valid": False, "trial_count": 0, "completed_trials": 0, "selected_hyperparameters": {}}
    try:
        with sqlite3.connect(path) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            required = {"trials", "trial_params", "trial_values"}
            if not required.issubset(tables):
                return {"available": True, "valid": False, "trial_count": 0, "completed_trials": 0, "selected_hyperparameters": {}}
            rows = connection.execute(
                "SELECT t.trial_id, t.state, tv.value "
                "FROM trials AS t LEFT JOIN trial_values AS tv ON tv.trial_id = t.trial_id"
            ).fetchall()
            parameter_rows = connection.execute("SELECT trial_id, param_name, param_value FROM trial_params").fetchall()
    except (OSError, sqlite3.Error):
        return {"available": True, "valid": False, "trial_count": 0, "completed_trials": 0, "selected_hyperparameters": {}}
    complete = [row for row in rows if row[1] == "COMPLETE"]
    valid = bool(rows) and all(row[2] is not None for row in complete)
    if valid and complete:
        best_trial = min(complete, key=lambda row: row[2])
        selected = {
            name: _decode_optuna_value(value)
            for trial_id, name, value in parameter_rows
            if trial_id == best_trial[0]
        }
    else:
        selected = {}
    return {
        "available": True,
        "valid": valid,
        "trial_count": len(rows),
        "completed_trials": len(complete),
        "selected_hyperparameters": selected,
        "states": {state: sum(row[1] == state for row in rows) for state in {row[1] for row in rows}},
    }


def _initial_tuning_metadata(do_tune, checkpoint):
    return {
        "schema_version": 1,
        "tuning_requested": bool(do_tune),
        "hyperparameter_source": "current_run_tuning" if do_tune else "unknown",
        "tuning_budget": _configured_tuning_budget(),
        "completed_trials": 0,
        "trial_count": 0,
        "selected_hyperparameters": {},
        "checkpoint_source": str(checkpoint) if checkpoint else None,
        "tuning_status": "in_progress",
    }


def _final_tuning_metadata(log_dir, do_tune, checkpoint, failure=False):
    local = _study_summary(Path(log_dir) / "hyperparameter_tuning_logs.db")
    checkpoint_summary = _study_summary(checkpoint)
    summary = local if local["available"] else checkpoint_summary
    configured_budget = _configured_tuning_budget()
    metadata = _initial_tuning_metadata(do_tune, checkpoint)
    metadata.update({
        "tuning_budget": configured_budget,
        "completed_trials": summary.get("completed_trials", 0),
        "trial_count": summary.get("trial_count", 0),
        "selected_hyperparameters": summary.get("selected_hyperparameters", {}),
    })
    if failure:
        metadata.update({"hyperparameter_source": "current_run_tuning" if do_tune else "unknown", "tuning_status": "failed"})
    elif do_tune:
        if not local["available"]:
            metadata.update({"hyperparameter_source": "fixed_hyperparameters", "tuning_status": "not_applicable"})
        elif local["valid"] and local["trial_count"] == local["completed_trials"]:
            metadata.update({"hyperparameter_source": "current_run_tuning", "tuning_status": "completed"})
        else:
            metadata.update({"hyperparameter_source": "current_run_tuning", "tuning_status": "incomplete"})
    elif checkpoint:
        metadata.update({"hyperparameter_source": "reused_tuned", "tuning_status": "completed" if checkpoint_summary["valid"] else "unknown"})
    elif local["valid"] and local["trial_count"] == local["completed_trials"] == 1 and summary["selected_hyperparameters"]:
        metadata.update({"hyperparameter_source": "random_sampling", "tuning_status": "completed"})
    elif not local["available"]:
        metadata.update({"hyperparameter_source": "fixed_hyperparameters", "tuning_status": "not_applicable"})
    else:
        metadata.update({"hyperparameter_source": "unknown", "tuning_status": "unknown"})
    return metadata


def _record_tuning_metadata(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        do_tune = kwargs.get("do_tune", args[0] if args else False)
        log_dir = kwargs.get("log_dir", args[2] if len(args) > 2 else None)
        checkpoint = kwargs.get("checkpoint", None)
        if log_dir is not None:
            try:
                _write_tuning_metadata(log_dir, _initial_tuning_metadata(do_tune, checkpoint))
            except OSError as exc:
                logging.warning("Could not write tuning metadata: %s", exc)
        try:
            result = function(*args, **kwargs)
        except Exception:
            if log_dir is not None:
                try:
                    _write_tuning_metadata(log_dir, _final_tuning_metadata(log_dir, do_tune, checkpoint, failure=True))
                except OSError as exc:
                    logging.warning("Could not write failed tuning metadata: %s", exc)
            raise
        if log_dir is not None:
            try:
                _write_tuning_metadata(log_dir, _final_tuning_metadata(log_dir, do_tune, checkpoint))
            except OSError as exc:
                logging.warning("Could not write tuning metadata: %s", exc)
        return result

    return wrapped


@gin.configurable("tune_hyperparameters_deprecated")
def choose_and_bind_hyperparameters_scikit_optimize(
    do_tune: bool,
    data_dir: Path,
    log_dir: Path,
    seed: int,
    run_mode: RunMode = RunMode.classification,
    checkpoint: str = None,
    scopes: list[str] = [],
    n_initial_points: int = 3,
    n_calls: int = 20,
    folds_to_tune_on: int = None,
    checkpoint_file: str = "hyperparameter_tuning_logs.json",
    generate_cache: bool = False,
    load_cache: bool = False,
    debug: bool = False,
    verbose: bool = False,
    wandb: bool = False,
):
    """Choose hyperparameters to tune and bind them to gin.

    Args:
        wandb: Whether we use wandb or not.
        load_cache: Load cached data if available.
        generate_cache: Generate cache data.
        do_tune: Whether to tune hyperparameters or not.
        data_dir: Path to the data directory.
        log_dir: Path to the log directory.
        seed: Random seed.
        run_mode: The run mode of the experiment.
        checkpoint: Name of the checkpoint run to load previously explored hyperparameters from.
        scopes: List of gin scopes to search for hyperparameters to tune.
        n_initial_points: Number of initial points to explore.
        n_calls: Number of iterations to optimize the hyperparameters.
        folds_to_tune_on: Number of folds to tune on.
        checkpoint_file: Name of the checkpoint file.
        debug: Whether to load less data.
        verbose: Set to true to increase log output.

    Raises:
        ValueError: If checkpoint is not None and the checkpoint does not exist.
    """
    logging.warning(
        "This function is deprecated and will be removed in the future. Use choose_and_bind_hyperparameters_optuna instead."
    )
    hyperparams = {}

    if len(scopes) == 0 or folds_to_tune_on is None:
        logging.warning("No scopes and/or folds to tune on, skipping tuning.")
        return

    # Collect hyperparameters.
    hyperparams_bounds, hyperparams_names = collect_bound_hyperparameters(hyperparams, scopes)

    if do_tune and not hyperparams_bounds:
        logging.info("No hyperparameters to tune, skipping tuning.")
        return

    # Attempt checkpoint loading
    configuration, evaluation = None, None
    if checkpoint:
        checkpoint_path = checkpoint / checkpoint_file
        if not checkpoint_path.exists():
            logging.warning(f"Hyperparameter checkpoint {checkpoint_path} does not exist.")
            logging.info("Attempting to find latest checkpoint file.")
            checkpoint_path = find_checkpoint(log_dir.parent, checkpoint_file)
        # Check if we found a checkpoint file
        if checkpoint_path:
            n_calls, configuration, evaluation = load_checkpoint(checkpoint_path, n_calls)
            # Check if we surpassed maximum tuning iterations
            if n_calls <= 0:
                logging.log(
                    TUNE,
                    "No more hyperparameter tuning iterations left, skipping tuning.",
                )
                logging.info("Training with these hyperparameters:")
                bind_gin_params(hyperparams_names, configuration[np.argmin(evaluation)])  # bind best hyperparameters
                return
        else:
            logging.warning("No checkpoint file found, starting from scratch.")

    # Function that trains the model with the given hyperparameters.
    def bind_params_and_train(hyperparams):
        with tempfile.TemporaryDirectory(dir=log_dir) as temp_dir:
            bind_gin_params(hyperparams_names, hyperparams)
            if not do_tune:
                return 0
            return execute_repeated_cv(
                data_dir,
                Path(temp_dir),
                seed,
                mode=run_mode,
                cv_repetitions_to_train=1,
                cv_folds_to_train=folds_to_tune_on,
                generate_cache=generate_cache,
                load_cache=load_cache,
                test_on="val",
                debug=debug,
                verbose=verbose,
                wandb=wandb,
            )

    header = ["ITERATION"] + hyperparams_names + ["LOSS AT ITERATION"]

    def tune_step_callback(res):
        with open(log_dir / checkpoint_file, "w") as f:
            data = {
                "x_iters": res.x_iters,
                "func_vals": res.func_vals,
            }
            f.write(json.dumps(data, cls=JsonResultLoggingEncoder))
            table_cells = [len(res.x_iters)] + res.x_iters[-1] + [res.func_vals[-1]]
            highlight = res.x_iters[-1] == res.x  # highlight if best so far
            log_table_row(header, TUNE)
            log_table_row(table_cells, TUNE, align=Align.RIGHT, header=header, highlight=highlight)
            wandb_log({"hp-iteration": len(res.x_iters)})

    if do_tune:
        log_full_line("STARTING TUNING", level=TUNE, char="=")
        logging.log(
            TUNE,
            f"Applying Bayesian Optimization from {n_initial_points} points in {n_calls} "
            f"iterations on {folds_to_tune_on} folds.",
        )
        log_table_row(header, TUNE)
    else:
        logging.log(TUNE, "Hyperparameter tuning disabled")
        if configuration:
            # We have loaded a checkpoint, use the best hyperparameters.
            logging.info("Training with the best hyperparameters from loaded checkpoint:")
            bind_gin_params(hyperparams_names, configuration[np.argmin(evaluation)])
        else:
            logging.log(TUNE, "Choosing hyperparameters randomly from bounds.")
            n_initial_points = 1
            n_calls = 1

    # Call gaussian process. To choose a random set of hyperparameters this functions is also called.
    res = gp_minimize(
        bind_params_and_train,
        hyperparams_bounds,
        x0=configuration,
        y0=evaluation,
        n_calls=n_calls,
        n_initial_points=n_initial_points,
        random_state=seed,
        noise=1e-10,  # The models are deterministic, but noise is needed for the gp to work.
        callback=tune_step_callback if do_tune else None,
    )
    logging.disable(level=NOTSET)

    if do_tune:
        log_full_line("FINISHED TUNING", level=TUNE, char="=", num_newlines=4)

    logging.info("Training with these hyperparameters:")
    bind_gin_params(hyperparams_names, res.x)


@_record_tuning_metadata
@gin.configurable("tune_hyperparameters")
def choose_and_bind_hyperparameters_optuna(
    do_tune: bool,
    data_dir: Path,
    log_dir: Path,
    seed: int,
    run_mode: RunMode = RunMode.classification,
    checkpoint: str = None,
    scopes: list[str] = [],
    n_initial_points: int = 3,
    n_calls: int = 20,
    sampler=optuna.samplers.GPSampler,
    folds_to_tune_on: int = None,
    checkpoint_file: str = "hyperparameter_tuning_logs.db",
    generate_cache: bool = False,
    load_cache: bool = False,
    debug: bool = False,
    verbose: bool = False,
    wandb: bool = False,
    plot: bool = True,
):
    """Choose hyperparameters to tune and bind them to gin. Uses Optuna for hyperparameter optimization.

    Args:
        plot: Whether to plot hyperparameter importances.
        sampler: The sampler to use for hyperparameter optimization.
        wandb: Whether we use wandb or not.
        load_cache: Load cached data if available.
        generate_cache: Generate cache data.
        do_tune: Whether to tune hyperparameters or not.
        data_dir: Path to the data directory.
        log_dir: Path to the log directory.
        seed: Random seed.
        run_mode: The run mode of the experiment.
        checkpoint: Name of the checkpoint run to load previously explored hyperparameters from.
        scopes: List of gin scopes to search for hyperparameters to tune.
        n_initial_points: Number of initial points to explore.
        n_calls: Number of iterations to optimize the hyperparameters.
        folds_to_tune_on: Number of folds to tune on.
        checkpoint_file: Name of the checkpoint file.
        debug: Whether to load less data.
        verbose: Set to true to increase log output.

    Raises:
        ValueError: If checkpoint is not None and the checkpoint does not exist.
    """
    hyperparams = {}

    if len(scopes) == 0 or folds_to_tune_on is None:
        logging.warning("No scopes and/or folds to tune on, skipping tuning.")
        return

    # Collect hyperparameters.
    hyperparams_bounds, hyperparams_names = collect_bound_hyperparameters(hyperparams, scopes)

    if do_tune and not hyperparams_bounds:
        logging.info("No hyperparameters to tune, skipping tuning.")
        return

    # Function that trains the model with the given hyperparameters.

    header = ["ITERATION"] + hyperparams_names + ["LOSS AT ITERATION"]

    # Optuna objective function
    def objective(trial, hyperparams_bounds, hyperparams_names):
        # Optuna objective function
        hyperparams = {}
        logging.info(f"Bounds: {hyperparams_bounds}, Names: {hyperparams_names}")
        for name, value in zip(hyperparams_names, hyperparams_bounds):
            if isinstance(value, tuple):

                def suggest_int_param(trial, name, value):
                    return trial.suggest_int(
                        name,
                        value[0],
                        value[1],
                        log=value[2] == "log" if len(value) == 3 else False,
                    )

                def suggest_float_param(trial, name, value):
                    return trial.suggest_float(
                        name,
                        value[0],
                        value[1],
                        log=value[2] == "log" if len(value) == 3 else False,
                    )

                def suggest_categorical_param(trial, name, value):
                    return trial.suggest_categorical(name, value)

                # Then in the objective function:
                if isinstance(value[0], int) and isinstance(value[1], int):
                    hyperparams[name] = suggest_int_param(trial, name, value)
                elif isinstance(value[0], (int, float)) and isinstance(value[1], (int, float)):
                    hyperparams[name] = suggest_float_param(trial, name, value)
                else:
                    hyperparams[name] = suggest_categorical_param(trial, name, value)
            else:
                hyperparams[name] = trial.suggest_categorical(name, value)
        return bind_params_and_train(hyperparams)

    def tune_step_callback(study: optuna.study.Study, trial: optuna.trial.FrozenTrial):
        table_cells = [
            str(len(study.trials)),
            *list(study.trials[-1].params.values()),
            study.trials[-1].value,
        ]
        highlight = study.trials[-1] == study.best_trial  # highlight if best so far
        log_table_row(header, TUNE)
        log_table_row(table_cells, TUNE, align=Align.RIGHT, header=header, highlight=highlight)
        wandb_log({"HP-optimization-iteration": len(study.trials)})

    if do_tune:
        log_full_line("STARTING TUNING", level=TUNE, char="=")
        logging.log(
            TUNE,
            f"Applying {sampler} from {n_initial_points} points in {n_calls} iterations on {folds_to_tune_on} folds.",
        )
        log_table_row(header, TUNE)
    else:
        logging.log(TUNE, "Hyperparameter tuning disabled")
        if checkpoint:
            study = optuna.load_study(study_name="tuning", storage="sqlite:///" + str(checkpoint))
            configuration = study.best_params
            # We have loaded a checkpoint, use the best hyperparameters.
            logging.info("Training with the best hyperparameters from loaded checkpoint:")
            bind_gin_params(configuration)
            return
        else:
            logging.log(
                TUNE,
                "Choosing hyperparameters randomly from bounds using hp tuning as no earlier checkpoint supplied.",
            )
            n_initial_points = 1
            n_calls = 1

    def bind_params_and_train(hyperparams):
        with tempfile.TemporaryDirectory(dir=log_dir) as temp_dir:
            bind_gin_params(hyperparams)
            if not do_tune:
                return 0
            score = execute_repeated_cv(
                data_dir,
                Path(temp_dir),
                seed,
                mode=run_mode,
                cv_repetitions_to_train=1,
                cv_folds_to_train=folds_to_tune_on,
                generate_cache=generate_cache,
                load_cache=load_cache,
                test_on="val",
                debug=debug,
                verbose=verbose,
                wandb=wandb,
            )
            logging.info(f"Score: {score}")
            return score

    if isinstance(sampler, optuna.samplers.GPSampler):
        sampler = sampler(seed=seed, n_startup_trials=n_initial_points, deterministic_objective=True)
    else:
        sampler = sampler(seed=seed)
    pruner = optuna.pruners.HyperbandPruner()
    # Optuna study
    # Attempt checkpoint loading
    if checkpoint and checkpoint.exists():
        logging.warning(f"Hyperparameter checkpoint {checkpoint} does not exist.")
        # logging.info("Attempting to find latest checkpoint file.")
        # checkpoint_path = find_checkpoint(log_dir.parent, checkpoint_file)
        # Check if we found a checkpoint file
        logging.info(f"Loading checkpoint at {checkpoint}")
        study = optuna.load_study(
            study_name="tuning",
            storage="sqlite:///" + str(checkpoint),
            sampler=sampler,
            pruner=pruner,
        )
        n_calls = n_calls - len(study.trials)
    else:
        if checkpoint:
            logging.warning("Checkpoint path given as flag but not found, starting from scratch.")
        study = optuna.create_study(
            sampler=sampler,
            storage="sqlite:///" + str(log_dir / checkpoint_file),
            study_name="tuning",
            pruner=pruner,
            load_if_exists=True,
        )

    callbacks = [tune_step_callback]
    if wandb:
        wandb_kwargs = {
            "config": {"sampler": sampler},
            "allow_val_change": True,
        }
        wandbc = WeightsAndBiasesCallback(metric_name="loss", wandb_kwargs=wandb_kwargs)
        callbacks.append(wandbc)

    logging.info(f"Starting or resuming Optuna study with {n_calls} trails and callbacks: {callbacks}.")
    if n_calls > 0:
        study.optimize(
            lambda trail: objective(trail, hyperparams_bounds, hyperparams_names),
            n_trials=n_calls,
            callbacks=callbacks,
            gc_after_trial=True,
        )
    else:
        logging.info("No more hyperparameter tuning iterations left, skipping tuning.")
        logging.info("Training with these hyperparameters:")
        bind_gin_params(study.best_params)
        return
    logging.disable(level=NOTSET)

    if do_tune:
        log_full_line("FINISHED TUNING", level=TUNE, char="=", num_newlines=4)

    logging.info("Training with these hyperparameters:")
    bind_gin_params(study.best_params)

    if plot:
        try:
            logging.info("Plotting hyperparameter importances.")
            plot_param_importances(study)
            plt.savefig(log_dir / "param_importances.png")
            plot_optimization_history(study)
            plt.savefig(log_dir / "optimization_history.png")
        except Exception as e:
            logging.error(f"Failed to plot hyperparameter importances: {e}")


def collect_bound_hyperparameters(hyperparams, scopes):
    for scope in scopes:
        with gin.config_scope(scope):
            hyperparams.update(get_gin_hyperparameters())
    hyperparams_names = list(hyperparams.keys())
    hyperparams_bounds = list(hyperparams.values())
    return hyperparams_bounds, hyperparams_names


def load_checkpoint(checkpoint_path, n_calls):
    logging.info(f"Loading checkpoint at {checkpoint_path}")
    with open(checkpoint_path, "r") as f:
        data = json.loads(f.read())
        x0 = data["x_iters"]
        y0 = data["func_vals"]
    n_calls -= len(x0)
    logging.log(TUNE, f"Checkpoint contains {len(x0)} points.")
    return n_calls, x0, y0


def find_checkpoint(log_dir, checkpoint_file):
    """Find the latest checkpoint in the log directory."""
    hyperparameters = sorted(log_dir.glob(f"*/{checkpoint_file}"), reverse=True)
    if not hyperparameters:
        return None
    return hyperparameters[0]
