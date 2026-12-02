"""Synthetic coverage for the mixed-frequency prediction path."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
import gin
from pytorch_lightning import Trainer
from torch.utils.data import DataLoader

from icu_benchmarks.constants import RunMode
from icu_benchmarks.data.constants import DataSegment as Segment, DataSplit as Split
from icu_benchmarks.data.loader import PredictionPolarsDataset
from icu_benchmarks.data.mixed_frequency import (
    MixedFrequencyDataset,
    MixedFrequencyPairSampler,
    MixedFrequencyValidationSampler,
)
from icu_benchmarks.data.preprocessor import PolarsClassificationPreprocessor
from icu_benchmarks.data.split_process_data import preprocess_mixed_frequency_data
from icu_benchmarks.models.dl_models.rnn import LSTMNet
from icu_benchmarks.models.train import train_common
from icu_benchmarks.run_utils import parse_args


FILES = {Segment.dynamic: "dyn.parquet", Segment.outcome: "outc.parquet", Segment.static: "sta.parquet"}
VARS = {"GROUP": "stay_id", "SEQUENCE": "time", "LABEL": "label", "DYNAMIC": ["x"], "STATIC": ["age"]}


def write_view(path: Path, ids=range(12), *, test_value=None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    dynamic_rows = []
    for stay_id in ids:
        lengths = {"hirid": 2, "hirid_5min": 4, "hirid_15min": 3}
        length = lengths.get(path.name, 2)
        values = [float(stay_id + 1), None] + [float(stay_id + 2)] * max(0, length - 2)
        if test_value is not None:
            values[0] = test_value
        dynamic_rows.extend({"stay_id": stay_id, "time": index, "x": value} for index, value in enumerate(values))
    pl.DataFrame(dynamic_rows).write_parquet(path / "dyn.parquet")
    pl.DataFrame({"stay_id": ids, "label": [stay_id % 2 for stay_id in ids]}).write_parquet(path / "outc.parquet")
    pl.DataFrame({"stay_id": ids, "age": [40.0 + stay_id for stay_id in ids]}).write_parquet(path / "sta.parquet")


def frequency_dirs(tmp_path: Path) -> dict[str, Path]:
    dirs = {frequency: tmp_path / name for frequency, name in (("1h", "hirid"), ("5min", "hirid_5min"), ("15min", "hirid_15min"))}
    for path in dirs.values():
        write_view(path)
    return dirs


def preprocess(tmp_path: Path, *, include_test_frequency=True, manifest=None):
    return preprocess_mixed_frequency_data(
        frequency_dirs(tmp_path),
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=7,
        cv_repetitions=2,
        cv_folds=2,
        repetition_index=0,
        fold_index=0,
        split_manifest_path=manifest,
        include_test_frequency=include_test_frequency,
    )


def test_cli_parses_mixed_frequency_directories(tmp_path):
    args = parse_args(
        [
            "-d",
            str(tmp_path / "hirid"),
            "-t",
            "BinaryClassification",
            "--mixed-frequency-dirs",
            f"1h={tmp_path / 'hirid'}",
            f"5min={tmp_path / 'hirid_5min'}",
            f"15min={tmp_path / 'hirid_15min'}",
        ]
    )
    assert set(args.mixed_frequency_dirs) == {"1h", "5min", "15min"}


def view_dataset(view, split=Split.train):
    return PredictionPolarsDataset({split: view}, split=split, vars=VARS, ram_cache=False)


def test_splits_align_and_manifest_is_written(tmp_path):
    manifest = tmp_path / "logs" / "split_manifest.parquet"
    data = preprocess(tmp_path, manifest=manifest)
    ids = {
        frequency: {
            split: set(view_dataset(data.views[split][frequency], split)._stay_order)
            for split in (Split.train, Split.val)
        }
        for frequency in ("1h", "5min")
    }
    test_ids = set(view_dataset(data.views[Split.test]["15min"], Split.test)._stay_order)
    assert ids["1h"] == ids["5min"]
    assert set.union(*ids["1h"].values()) | test_ids == set(range(12))
    assert not ids["1h"][Split.train] & ids["1h"][Split.val]
    assert not ids["1h"][Split.train] & test_ids
    assert not ids["1h"][Split.val] & test_ids
    assert manifest.exists()


def test_mismatched_ids_and_labels_are_rejected(tmp_path):
    dirs = frequency_dirs(tmp_path)
    outcome = pl.read_parquet(dirs["5min"] / "outc.parquet").with_columns(
        pl.when(pl.col("stay_id") == 3).then(1 - pl.col("label")).otherwise(pl.col("label")).alias("label")
    )
    outcome.write_parquet(dirs["5min"] / "outc.parquet")
    with pytest.raises(ValueError, match="labels|stay IDs"):
        preprocess_mixed_frequency_data(
            dirs,
            file_names=FILES,
            preprocessor=PolarsClassificationPreprocessor,
            use_static=True,
            vars=VARS,
            cv_repetitions=2,
            cv_folds=2,
        )


def test_preprocessing_uses_training_views_only_and_is_frequency_local(tmp_path):
    dirs = frequency_dirs(tmp_path / "normal")
    first = preprocess_mixed_frequency_data(
        dirs,
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=7,
        cv_repetitions=2,
        cv_folds=2,
    )
    extreme_dirs = frequency_dirs(tmp_path / "extreme")
    write_view(extreme_dirs["15min"], test_value=1_000_000.0)
    second = preprocess_mixed_frequency_data(
        extreme_dirs,
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=7,
        cv_repetitions=2,
        cv_folds=2,
    )
    for frequency in ("1h", "5min"):
        assert first.views[Split.train][frequency][Segment.features].equals(
            second.views[Split.train][frequency][Segment.features]
        )
    for frequency in ("1h", "5min"):
        dataset = view_dataset(first.views[Split.train][frequency])
        assert dataset.get_feature_names() == view_dataset(first.views[Split.val][frequency], Split.val).get_feature_names()
        for index in range(len(dataset)):
            values, _, _ = dataset[index]
            assert torch.isclose(values[0, 0], values[1, 0])


def synthetic_view(lengths: list[int], labels=(0, 1, 0, 1)):
    features = []
    outcomes = []
    for stay_id, length in enumerate(lengths):
        features.extend({"stay_id": stay_id, "time": t, "x": float(stay_id + t)} for t in range(length))
        outcomes.append({"stay_id": stay_id, "label": labels[stay_id]})
    return {Split.train: {Segment.features: pl.DataFrame(features), Segment.outcome: pl.DataFrame(outcomes)}}


def mixed_dataset():
    views = {
        "1h": PredictionPolarsDataset(synthetic_view([2, 2, 2, 2]), vars={**VARS, "STATIC": []}, ram_cache=False),
        "5min": PredictionPolarsDataset(synthetic_view([4, 4, 4, 4]), vars={**VARS, "STATIC": []}, ram_cache=False),
    }
    return MixedFrequencyDataset(views)


def test_sampler_is_epoch_seeded_reproducible_and_worker_safe():
    first = mixed_dataset()
    sampler = MixedFrequencyPairSampler(first, seed=11)
    epoch_zero = list(sampler)
    epoch_one = list(sampler)
    assert sorted(patient for patient, _ in epoch_zero) == list(range(4))
    assert sorted(patient for patient, _ in epoch_one) == list(range(4))
    assert sampler.epoch_seeds == [11, 1_000_014]

    second = mixed_dataset()
    repeat = MixedFrequencyPairSampler(second, seed=11)
    assert list(repeat) == epoch_zero
    assert list(repeat) == epoch_one

    loader = DataLoader(first, batch_size=2, sampler=MixedFrequencyPairSampler(first, seed=11), num_workers=2)
    assert sum(batch[0].shape[0] for batch in loader) == 4


def test_lightning_regenerates_sampler_each_epoch():
    torch.manual_seed(4)
    dataset = mixed_dataset()
    sampler = MixedFrequencyPairSampler(dataset, seed=31)
    loader = DataLoader(dataset, batch_size=2, sampler=sampler, drop_last=False)
    model = LSTMNet(
        input_size=dataset[(0, 0)][0].unsqueeze(0).shape,
        hidden_dim=2,
        layer_dim=1,
        num_classes=2,
        run_mode=RunMode.classification,
        epochs=2,
        loss=F.cross_entropy,
    )
    trainer = Trainer(
        max_epochs=2,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
        devices=1,
    )
    trainer.fit(model, train_dataloaders=loader)
    assert sampler.epoch_seeds == [31, 1_000_034]


def test_padding_masks_and_validation_pairs():
    dataset = mixed_dataset()
    short = dataset[(0, 0)]
    long = dataset[(0, 1)]
    assert short[0].shape == long[0].shape == (4, 1)
    assert short[2].tolist() == [False, True, False, False]
    assert long[2].tolist() == [False, False, False, True]

    validation_sampler = MixedFrequencyValidationSampler(dataset)
    pairs = list(validation_sampler)
    assert len(pairs) == 8
    assert pairs == [(patient, frequency) for patient in range(4) for frequency in (0, 1)]


def test_tuning_path_does_not_read_15min(tmp_path, monkeypatch):
    dirs = frequency_dirs(tmp_path)
    import icu_benchmarks.data.split_process_data as split_process_data

    original_read = split_process_data.pl.read_parquet

    def read_without_test(path, *args, **kwargs):
        if "hirid_15min" in str(path):
            pytest.fail("tuning preprocessing read the 15-minute directory")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(split_process_data.pl, "read_parquet", read_without_test)
    data = preprocess_mixed_frequency_data(
        dirs,
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        cv_repetitions=2,
        cv_folds=2,
        include_test_frequency=False,
    )
    assert set(data.train) == set(data.val) == set(data.test) == {"1h", "5min"}


def test_lightning_val_loss_is_equal_patient_frequency_weighted(tmp_path):
    torch.manual_seed(3)
    dataset = mixed_dataset()
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=MixedFrequencyValidationSampler(dataset),
        drop_last=False,
    )
    model = LSTMNet(
        input_size=next(iter(loader))[0].shape,
        hidden_dim=2,
        layer_dim=1,
        num_classes=2,
        run_mode=RunMode.classification,
        epochs=1,
        loss=F.cross_entropy,
    )
    expected_losses = []
    model.eval()
    with torch.no_grad():
        for pair in MixedFrequencyValidationSampler(dataset):
            values, labels, mask = dataset[pair]
            output = model(values.unsqueeze(0))[0][mask]
            expected_losses.append(F.cross_entropy(output, labels[mask].long()).item())
    expected = float(np.mean(expected_losses))

    trainer = Trainer(
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
        devices=1,
    )
    trainer.validate(model, dataloaders=loader, verbose=False)
    observed = float(trainer.callback_metrics["val/loss"])
    assert observed == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_mixed_train_common_cpu_smoke(tmp_path):
    gin.clear_config()
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)
    data = preprocess(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    result = train_common(
        data,
        log_dir=log_dir,
        model=LSTMNet,
        mode=RunMode.classification,
        epochs=1,
        patience=1,
        batch_size=2,
        cpu=True,
        num_workers=0,
        ram_cache=False,
        persistent_workers=False,
        precision=32,
        mixed_seed=19,
    )
    assert np.isfinite(result)
    assert (log_dir / "test_metrics.json").exists()
