import logging
import json
import os
from pathlib import Path
from typing import Literal, Optional

import gin
import numpy as np
import polars as pl
import torch
from joblib import load
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, ConcatDataset

from icu_benchmarks.constants import RunMode
from icu_benchmarks.data.target_transform import TargetTransform
from icu_benchmarks.data.constants import DataSegment, DataSplit as DataSplit
from icu_benchmarks.data.loader import (
    GRUDPredictionPandasDataset,
    GRUDPredictionPolarsDataset,
    ImputationPandasDataset,
    PredictionPandasDataset,
    PredictionPolarsDataset,
    _grud_reference_means,
)
from icu_benchmarks.data.mixed_frequency import (
    MixedFrequencyData,
    MixedFrequencyDataset,
    MixedFrequencyPairSampler,
    MixedFrequencyValidationSampler,
)
from icu_benchmarks.models import DLModel, MLModelClassifier, MLModelRegression
from icu_benchmarks.models.utils import JSONMetricsLogger, ensure_tuning_metadata, save_config_file
from icu_benchmarks.paired_inference import resolve_gin_value
from icu_benchmarks.profiling import RuntimeProfiler

cpu_core_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
cpu_core_count = 1 if not cpu_core_count else cpu_core_count  #  os.cpu_count possibly None


def assure_minimum_length(dataset: Dataset) -> Dataset:
    if len(dataset) < 2:
        return ConcatDataset([dataset, dataset])
    return dataset


def _source_grud_reference_means(source_dir: Path) -> np.ndarray:
    """Recover GRU-D's source-training reference means without touching target data."""
    checkpoint_path = next(
        (
            Path(source_dir) / name
            for name in ("model.ckpt", "model-v1.ckpt", "last.ckpt")
            if (Path(source_dir) / name).is_file()
        ),
        None,
    )
    if checkpoint_path is None:
        raise ValueError(f"No source GRU-D checkpoint found in {source_dir}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    means = checkpoint.get("grud_reference_means")
    if means is None:
        raise ValueError(
            "Source GRU-D checkpoint has no saved reference means; refusing to fit them from target data."
        )
    return np.asarray(means, dtype=np.float32)


def _configured_dataset_vars(dataset_class: type) -> dict:
    """Read the vars binding without constructing a dataset just to inspect it."""
    selectors = [f"{dataset_class.__name__}.vars"]
    if issubclass(dataset_class, (GRUDPredictionPolarsDataset, PredictionPolarsDataset)):
        selectors.extend(("CommonPolarsDataset.vars", "PredictionPolarsDataset.vars"))
    else:
        selectors.extend(("CommonPandasDataset.vars", "PredictionPandasDataset.vars"))
    for selector in selectors:
        try:
            return resolve_gin_value(gin.query_parameter(selector))
        except (KeyError, ValueError):
            continue
    raise ValueError(f"No Gin vars binding found for {dataset_class.__name__}.")


@gin.configurable("train_common")
def train_common(
    data: dict[str, dict[str, pl.DataFrame]],
    log_dir: Path,
    eval_only: bool = False,
    load_weights: bool = False,
    source_dir: Path = Path(""),
    reproducible: bool = True,
    mode: str = RunMode.classification,
    model: DLModel | MLModelClassifier | MLModelRegression | object = gin.REQUIRED,
    weight: str = "",
    optimizer: type = Adam,
    precision: Optional[Literal[16, 32, 64, "16-mixed", "bf16", "bf16-mixed", "16-true"]] = 32,
    batch_size: int = 1,
    epochs: int = 100,
    patience: int = 20,
    min_delta: float = 1e-5,
    test_on: str = DataSplit.test,
    dataset_names: Optional[dict] = None,
    use_wandb: bool = False,
    cpu: bool = False,
    verbose: bool = False,
    ram_cache: bool = False,
    pl_model: bool = True,
    train_only: bool = False,
    num_workers: int = min(
        cpu_core_count,
        torch.cuda.device_count() * 8 * int(torch.cuda.is_available()),
        32,
    ),
    polars: bool = True,
    persistent_workers: bool = False,
    target_transform: Optional[TargetTransform] = None,
    mixed_seed: int = 0,
    source_only_preprocessing: bool = False,
    profiler: Optional[RuntimeProfiler] = None,
):
    """Common wrapper to train all benchmarked models.

    Args:
        data: Dict containing data to be trained on.
        log_dir: Path to directory where model output should be saved.
        eval_only: If set to true, skip training and only evaluate the model.
        load_weights: If set to true, skip training and load weights from source_dir instead.
        source_dir: If set to load weights, path to directory containing trained weights.
        reproducible: If set to true, set torch to run reproducibly.
        mode: Mode of the model. Can be one of the values of RunMode.
        model: Model to be trained.
        weight: Weight to be used for the loss function.
        optimizer: Optimizer to be used for training.
        precision: Pytorch precision to be used for training. Can be 16 or 32.
        batch_size: Batch size to be used for training.
        epochs: Number of epochs to train for.
        patience: Number of epochs to wait for improvement before early stopping.
        min_delta: Minimum change in loss to be considered an improvement.
        test_on: If set to "test", evaluate the model on the test set. If set to "val", evaluate on the validation set.
        use_wandb: If set to true, log to wandb.
        cpu: If set to true, run on cpu.
        verbose: Enable detailed logging.
        ram_cache: Whether to cache the data in RAM.
        pl_model: Loading a pytorch lightning model.
        num_workers: Number of workers to use for data loading.
        target_transform: Fitted preprocessing transform, required for regression.

    Returns:
        Native-unit MSE for regression, or test loss for other run modes.
    """

    if mode == RunMode.regression and target_transform is None:
        raise ValueError("Regression training/evaluation requires its preprocessing target transform.")
    if dataset_names is None:
        dataset_names = {"train": "default", "val": "default", "test": "default"}

    logging.info(f"Training model: {model.__name__}.")
    mixed_frequency = isinstance(data, MixedFrequencyData)

    dataset_classes: dict = {
        RunMode.imputation: ImputationPandasDataset,
        RunMode.classification: PredictionPolarsDataset if polars else PredictionPandasDataset,
        RunMode.regression: PredictionPolarsDataset if polars else PredictionPandasDataset,
    }
    model_dataset_classes = getattr(model, "prediction_dataset_classes", None)
    if model_dataset_classes is not None and mode != RunMode.imputation:
        dataset_class = model_dataset_classes["polars" if polars else "pandas"]
    else:
        dataset_class = dataset_classes[mode]

    logging.info(f"Using dataset class: {dataset_class.__name__}.")
    logging.info(f"Logging to directory: {log_dir}.")
    save_config_file(log_dir)  # We save the operative config before and also after training
    ensure_tuning_metadata(log_dir)
    train_sampler = None
    val_sampler = None
    if mixed_frequency:
        reference_means = None
        dataset_kwargs = {}
        if issubclass(dataset_class, (GRUDPredictionPandasDataset, GRUDPredictionPolarsDataset)):
            if load_weights:
                reference_means = _source_grud_reference_means(source_dir)
            else:
                variables = _configured_dataset_vars(dataset_class)
                train_features = [view[DataSegment.features] for view in data.train.values()]
                if hasattr(train_features[0], "select"):
                    combined_features = pl.concat(train_features, how="vertical_relaxed")
                else:
                    import pandas as pd

                    combined_features = pd.concat(train_features, ignore_index=True)
                reference_means = _grud_reference_means(combined_features, variables)
            dataset_kwargs = {"reference_means": reference_means}
        train_views = {
            frequency: dataset_class(
                {DataSplit.train: view},
                split=DataSplit.train,
                ram_cache=ram_cache,
                name=frequency,
                **dataset_kwargs,
            )
            for frequency, view in data.train.items()
        }
        val_views = {
            frequency: dataset_class(
                {DataSplit.val: view},
                split=DataSplit.val,
                ram_cache=ram_cache,
                name=frequency,
                **({"reference_means": reference_means} if reference_means is not None else {}),
            )
            for frequency, view in data.val.items()
        }
        train_dataset = MixedFrequencyDataset(train_views)
        val_dataset = MixedFrequencyDataset(val_views)
        train_sampler = MixedFrequencyPairSampler(train_dataset, seed=mixed_seed)
        val_sampler = MixedFrequencyValidationSampler(val_dataset)
        split_kwargs = {}
    else:
        train_dataset = dataset_class(
            data, split=DataSplit.train, ram_cache=ram_cache, name=dataset_names.get("train", "default")
        )
        reference_means = (
            train_dataset.get_reference_means() if hasattr(train_dataset, "get_reference_means") else None
        )
        split_kwargs = {"reference_means": reference_means} if reference_means is not None else {}
        val_dataset = dataset_class(
            data,
            split=DataSplit.val,
            ram_cache=ram_cache,
            name=dataset_names.get("val", "default"),
            **split_kwargs,
        )
        train_dataset, val_dataset = (
            assure_minimum_length(train_dataset),
            assure_minimum_length(val_dataset),
        )
    batch_size = min(batch_size, len(train_dataset), len(val_dataset))

    if not eval_only:
        logging.info(
            f"Training on {train_dataset.name} with {len(train_dataset)} samples and validating on {val_dataset.name} with"
            f" {len(val_dataset)} samples."
        )
    logging.info(f"Using {num_workers} workers for data loading.")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False if mixed_frequency else True,
        sampler=train_sampler,
        num_workers=num_workers,
        drop_last=False if mixed_frequency else True,
        persistent_workers=persistent_workers,
        pin_memory=not cpu,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        drop_last=False if mixed_frequency else True,
        persistent_workers=persistent_workers,
        pin_memory=not cpu,
    )

    if mixed_frequency:
        # Do not iterate the sampler here: its first iteration is the epoch-0
        # training selection and must remain untouched.
        sample_inputs = train_dataset[(0, 0)][0]
        sample_data = (
            [value.unsqueeze(0) for value in sample_inputs]
            if isinstance(sample_inputs, (list, tuple))
            else sample_inputs.unsqueeze(0)
        )
    else:
        sample_data = next(iter(train_loader))[0]
    data_shape = tuple(value.shape for value in sample_data) if isinstance(sample_data, (list, tuple)) else sample_data.shape

    if load_weights:
        model: DLModel | MLModelClassifier | MLModelRegression = load_model(
            model,
            source_dir,
            pl_model=pl_model,
            mode=mode,
            input_size=data_shape,
        )
        if mode == RunMode.regression and model.target_transform != target_transform:
            raise ValueError("Model and preprocessing target transforms do not match.")
    else:
        model_kwargs = dict(
            optimizer=optimizer,
            input_size=data_shape,
            epochs=epochs,
            run_mode=mode,
            cpu=cpu,
        )
        if reference_means is not None:
            model_kwargs["reference_means"] = reference_means
        model: DLModel | MLModelClassifier | MLModelRegression = model(**model_kwargs)

    source_evaluation = bool(load_weights and eval_only and source_only_preprocessing)
    if source_evaluation:
        source_columns = getattr(model, "trained_columns", None)
        target_columns = train_dataset.get_feature_names()
        if source_columns is None:
            raise ValueError(
                "Source checkpoint has no trained-column schema; refusing to evaluate it with target-derived metadata."
            )
        if list(source_columns) != list(target_columns):
            raise ValueError("Target feature names/order do not match the source checkpoint schema.")
        if target_transform is not None and model.target_transform != target_transform:
            raise ValueError("Model and source-only preprocessing target transforms do not match.")
        if isinstance(getattr(model, "loss_weights", None), torch.Tensor):
            model.loss_weights = model.loss_weights.to(model.device)
        loss_weight_status = getattr(model, "source_loss_weights_status", "legacy_unweighted")
        if loss_weight_status == "legacy_unweighted":
            logging.warning(
                "Source checkpoint has no serialized classification-loss weights; source-only test loss is unweighted."
            )
        (Path(log_dir) / "source_loss_weight_status.json").write_text(
            json.dumps({"status": loss_weight_status}, sort_keys=True) + "\n"
        )
    else:
        model.target_transform = target_transform
    if target_transform is not None and not source_evaluation:
        target_transform.save(log_dir)
    if not source_evaluation:
        model.set_weight(weight, train_dataset)
        model.set_trained_columns(train_dataset.get_feature_names())
    loggers = [TensorBoardLogger(log_dir), JSONMetricsLogger(log_dir)]
    devices = max(torch.cuda.device_count(), 1)

    if use_wandb:
        loggers.append(WandbLogger(save_dir=log_dir))
        logging.info("Use of wandb is detected. Only single gpu training is supported with wandb.")
        devices = 1

    callbacks = [
        EarlyStopping(
            monitor="val/loss",
            min_delta=min_delta,
            patience=patience,
            strict=False,
            verbose=verbose,
        ),
        # model.ckpt keeps the epoch with the best validation loss
        ModelCheckpoint(log_dir, filename="model", monitor="val/loss", mode="min", save_top_k=1, save_last=True),
        LearningRateMonitor(logging_interval="step"),
    ]
    if verbose:
        callbacks.append(TQDMProgressBar(refresh_rate=min(100, len(train_loader) // 2)))
    if profiler is not None:
        callbacks.append(profiler.callback())
    if precision in (16, "16-mixed", "bf16", "bf16-mixed"):
        torch.set_float32_matmul_precision("high")

    trainer = Trainer(
        max_epochs=epochs if model.requires_backprop else 1,
        min_epochs=1,  # We need at least one epoch to get results.
        callbacks=callbacks,
        precision=precision,
        accelerator="auto" if not cpu else "cpu",
        devices=devices,
        deterministic="warn" if reproducible else False,
        benchmark=not reproducible,
        enable_progress_bar=verbose,
        logger=loggers,
        num_sanity_val_steps=2,  # Helps catch errors in the validation loop before training begins.
        log_every_n_steps=5,
    )
    if not eval_only:
        if model.requires_backprop:
            logging.info("Training DL model.")
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
            logging.info("Training complete.")
        else:
            logging.info("Training ML model.")
            model.fit(train_dataset, val_dataset)
            model.save_model(log_dir, "last")
            logging.info("Training complete.")
    if train_only:
        logging.info("Finished training full model.")
        save_config_file(log_dir)
        return 0
    if mixed_frequency:
        test_views = data.val if test_on == DataSplit.val else data.test
        test_datasets = {
            frequency: dataset_class(
                {test_on: view},
                split=test_on,
                ram_cache=ram_cache,
                name=frequency,
                **({"reference_means": reference_means} if reference_means is not None else {}),
            )
            for frequency, view in test_views.items()
        }
        test_dataset = MixedFrequencyDataset(test_datasets)
        test_sampler = MixedFrequencyValidationSampler(test_dataset) if test_on == DataSplit.val else None
    else:
        test_dataset = dataset_class(
            data,
            split=test_on,
            name=dataset_names.get("test", "default"),
            ram_cache=ram_cache,
            **split_kwargs,
        )
        test_dataset = assure_minimum_length(test_dataset)
    logging.info(f"Testing on {test_dataset.name}  with {len(test_dataset)} samples.")
    test_loader = (
        DataLoader(
            test_dataset,
            batch_size=min(batch_size * 4, len(test_dataset)),
            shuffle=False,
            sampler=test_sampler if mixed_frequency else None,
            num_workers=num_workers,
            pin_memory=not cpu,
            drop_last=False if mixed_frequency else True,
            persistent_workers=persistent_workers,
        )
        if model.requires_backprop
        else DataLoader([test_dataset.to_tensor()], batch_size=1)
    )

    # Do not derive source model state from target labels during evaluation.
    if not source_evaluation:
        model.set_weight("balanced", train_dataset)
    score_name = "test/MSE_native" if mode == RunMode.regression else "test/loss"
    # EarlyStopping does not restore weights, so test a trained DL model on its best validation checkpoint
    ckpt_path = "best" if model.requires_backprop and not eval_only else None
    # YAIB checkpoints store the model class and RunMode enum, as in load_model.
    with torch.serialization.safe_globals([type(model), RunMode]):
        test_results = trainer.test(model, dataloaders=test_loader, ckpt_path=ckpt_path, verbose=verbose)
    if not test_results or score_name not in test_results[0]:
        raise ValueError(f"Test evaluation did not produce {score_name}; check that the test split has labeled targets.")
    test_loss = test_results[0][score_name]
    persist_shap_data(trainer, log_dir)
    save_config_file(log_dir)
    return test_loss


def persist_shap_data(trainer: Trainer, log_dir: Path):
    """
    Persist shap values to disk.
    Args:
        trainer: Pytorch lightning trainer object
        log_dir: Log directory
    """
    model = trainer.lightning_module
    for split in ("train", "test"):
        explanation = getattr(model, f"{split}_shap_values", None)
        if explanation is None:
            continue
        try:
            values = explanation.values
            if model.target_transform is not None:
                values = values / model.target_transform.scale
                np.save(log_dir / f"{split}_shap_base_values.npy", model.inverse_target(explanation.base_values))
            shaps = pl.DataFrame(schema=model.trained_columns, data=np.transpose(values))
            shaps.write_parquet(log_dir / f"{split}_shap_values.parquet")
            logging.info(f"Saved {split} shap values to {log_dir / f'{split}_shap_values.parquet'}")
        except Exception as e:
            # SHAP export is auxiliary; do not fail a completed run over it.
            logging.error(f"Failed to save {split} shap values: {e}")


def load_model(model, source_dir, pl_model=True, *, mode, input_size=None) -> DLModel | MLModelClassifier | MLModelRegression:
    # The run mode decides whether a legacy artifact without a target transform may be loaded.
    try:
        mode = RunMode(mode)
    except ValueError:
        raise ValueError(f"load_model requires a valid run mode, got {mode!r}.") from None
    if source_dir.exists():
        if model.requires_backprop:
            if (source_dir / "model.ckpt").exists():
                model_path = source_dir / "model.ckpt"
            elif (source_dir / "model-v1.ckpt").exists():
                model_path = source_dir / "model-v1.ckpt"
            elif (source_dir / "last.ckpt").exists():
                model_path = source_dir / "last.ckpt"
            else:
                raise Exception(f"No weights to load at path : {source_dir}")
            # YAIB checkpoints store the selected model class and RunMode enum.
            with torch.serialization.safe_globals([model, RunMode]):
                # Older Transformer checkpoints may lack input_size; the current
                # dataset shape is already available at the call site.
                checkpoint_kwargs = {} if input_size is None else {"input_size": input_size}
                model = model.load_from_checkpoint(model_path, **checkpoint_kwargs)
        else:
            model_path = source_dir / "model.joblib"
            if not model_path.exists():
                model_path = source_dir / "last.joblib"
            artifact = load(model_path)
            # Exports hold the fitted estimator (bare, or in a dict with regression state), not the YAIB wrapper.
            if not isinstance(artifact, dict):
                artifact = {"model": artifact}
            if mode == RunMode.regression and "target_transform" not in artifact:
                raise ValueError("Regression model has no target transform; retrain legacy models.")
            model = model(run_mode=mode)
            model.model = artifact["model"]
            if "target_transform" in artifact:
                model.target_transform = TargetTransform(**artifact["target_transform"])
            if artifact.get("trained_columns") is not None:
                model.set_trained_columns(artifact["trained_columns"])
            else:
                sidecar = Path(source_dir) / f"{model_path.stem}_trained_columns.json"
                if sidecar.is_file():
                    model.set_trained_columns(json.loads(sidecar.read_text()))
        if getattr(model, "target_transform", None) is not None and model.target_transform != TargetTransform.load(source_dir):
            raise ValueError("Model and target_transform.json do not match.")
    else:
        raise Exception(f"No weights to load at path : {source_dir}")
    logging.info(f"Loaded {type(model)} model from {model_path}")
    return model
