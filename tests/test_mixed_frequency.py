"""Synthetic coverage for the mixed-frequency prediction path."""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
import gin
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from icu_benchmarks.constants import RunMode
from icu_benchmarks import cross_validation as cross_validation_module
from icu_benchmarks import run as run_module
from icu_benchmarks.data.constants import DataSegment as Segment, DataSplit as Split
from icu_benchmarks.data.loader import (
    GRUDPredictionPolarsDataset,
    PredictionPolarsDataset,
)
from icu_benchmarks.data.mixed_frequency import (
    MixedFrequencyData,
    MixedFrequencyDataset,
    MixedFrequencyPairSampler,
    MixedFrequencyValidationSampler,
)
from icu_benchmarks.data.preprocessor import PolarsClassificationPreprocessor
import icu_benchmarks.data.split_process_data as split_process_data_module
from icu_benchmarks.data.split_process_data import (
    fitted_preprocessor_fingerprint,
    make_manifest_split_polars,
    make_single_split_polars,
    preprocess_data,
    preprocess_mixed_frequency_data,
    preprocess_mixed_frequency_data_source_only,
    preprocess_data_source_only,
)
from icu_benchmarks.models.dl_models.rnn import LSTMNet
from icu_benchmarks.models.dl_models.grud import GRUDNet
from icu_benchmarks.models.train import train_common
from icu_benchmarks.models.train import _source_grud_reference_means
from icu_benchmarks.run_utils import parse_args


FILES = {Segment.dynamic: "dyn.parquet", Segment.outcome: "outc.parquet", Segment.static: "sta.parquet"}
VARS = {"GROUP": "stay_id", "SEQUENCE": "time", "LABEL": "label", "DYNAMIC": ["x"], "STATIC": ["age"]}
GRUD_VARS = {**VARS, "DYNAMIC": ["x"], "STATIC": ["age"]}


@pytest.fixture(autouse=True)
def clean_gin():
    gin.clear_config()
    yield
    gin.clear_config()


def write_view(path: Path, ids=range(12), *, test_value=None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    ids = list(ids)
    dynamic_rows = []
    for stay_id in ids:
        length = 4 if "5min" in path.name else 3 if "15min" in path.name else 2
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


def preprocess(tmp_path: Path, *, include_test_frequency=True, manifest=None, train_size=None):
    dirs = frequency_dirs(tmp_path)
    return preprocess_mixed_frequency_data(
        {"1h": dirs["1h"], "5min": dirs["5min"]},
        test_frequency="15min",
        test_frequency_dir=dirs["15min"],
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=7,
        cv_repetitions=2,
        cv_folds=2,
        repetition_index=0,
        fold_index=0,
        train_size=train_size,
        split_manifest_path=manifest,
        include_test_frequency=include_test_frequency,
    )


def test_cross_hospital_preprocessing_is_source_only_and_target_ids_may_differ(tmp_path):
    source_dirs = {"1h": tmp_path / "hirid", "5min": tmp_path / "hirid_5min"}
    target_dirs = {"1h": tmp_path / "miiv", "5min": tmp_path / "miiv_5min"}
    source_ids = range(12)
    target_ids = range(100, 112)
    for path in source_dirs.values():
        write_view(path, source_ids)
    for path in target_dirs.values():
        write_view(path, target_ids, test_value=10_000.0)
    target_test = tmp_path / "miiv_15min"
    write_view(target_test, target_ids, test_value=10_000.0)

    source_split = make_single_split_polars(
        {Segment.outcome: pl.read_parquet(source_dirs["1h"] / "outc.parquet")},
        VARS,
        5,
        0,
        5,
        0,
        seed=17,
    )
    source_manifest = tmp_path / "source_manifest.parquet"
    pl.DataFrame(
        [
            {"seed": 17, "repetition": 0, "fold": 0, "split": split, "stay_id": stay_id}
            for split in ("train", "val", "test")
            for stay_id in source_split[split][Segment.outcome]["stay_id"].to_list()
        ]
    ).write_parquet(source_manifest)

    first, first_preprocessor = preprocess_mixed_frequency_data_source_only(
        source_dirs,
        target_dirs,
        target_test_frequency="15min",
        target_test_frequency_dir=target_test,
        source_split_manifest_path=source_manifest,
        target_split_manifest_path=tmp_path / "target_manifest.parquet",
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        target_split_seed=19,
    )
    source_fingerprint = fitted_preprocessor_fingerprint(first_preprocessor)

    for path in target_dirs.values():
        write_view(path, target_ids, test_value=-10_000.0)
    write_view(target_test, target_ids, test_value=-10_000.0)
    second, second_preprocessor = preprocess_mixed_frequency_data_source_only(
        source_dirs,
        target_dirs,
        target_test_frequency="15min",
        target_test_frequency_dir=target_test,
        source_split_manifest_path=source_manifest,
        target_split_manifest_path=tmp_path / "target_manifest_2.parquet",
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        target_split_seed=19,
    )

    assert fitted_preprocessor_fingerprint(second_preprocessor) == source_fingerprint
    assert set(first.test["15min"][Segment.outcome]["stay_id"]).issubset(set(target_ids))
    assert not first.test["15min"][Segment.features].equals(second.test["15min"][Segment.features])


@pytest.mark.parametrize("pair", [("1h", "5min"), ("1h", "15min"), ("15min", "5min")])
@pytest.mark.parametrize("test_frequency", ["1h", "15min", "5min"])
def test_source_only_mixed_preprocessing_accepts_all_paired_test_views(tmp_path, pair, test_frequency):
    source = {frequency: tmp_path / f"source_{frequency}" for frequency in set(pair)}
    target = {frequency: tmp_path / f"target_{frequency}" for frequency in set(pair)}
    for path in source.values():
        write_view(path, range(12))
    for path in target.values():
        write_view(path, range(100, 112))
    target_test = target.get(test_frequency, tmp_path / f"target_{test_frequency}")
    if test_frequency not in target:
        write_view(target_test, range(100, 112))

    split = make_single_split_polars(
        {Segment.outcome: pl.read_parquet(source[pair[0]] / "outc.parquet")},
        VARS,
        5,
        0,
        5,
        0,
        seed=17,
    )
    manifest = tmp_path / "source_manifest.parquet"
    pl.DataFrame(
        [
            {"seed": 17, "repetition": 0, "fold": 0, "split": split_name, "stay_id": stay_id}
            for split_name in ("train", "val", "test")
            for stay_id in split[split_name][Segment.outcome]["stay_id"].to_list()
        ]
    ).write_parquet(manifest)

    data, _ = preprocess_mixed_frequency_data_source_only(
        source,
        target,
        target_test_frequency=test_frequency,
        target_test_frequency_dir=target_test,
        source_split_manifest_path=manifest,
        target_split_manifest_path=tmp_path / "target_manifest.parquet",
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        target_split_seed=19,
    )
    assert test_frequency in data.test
    assert set(data.test[test_frequency][Segment.outcome]["stay_id"]).issubset(set(range(100, 112)))


def test_source_only_single_preprocessing_does_not_mutate_no_static_configs(tmp_path):
    source = tmp_path / "source"
    target = tmp_path / "target"
    write_view(source, range(12))
    write_view(target, range(100, 112))
    files = dict(FILES)
    vars = dict(VARS)
    original_files, original_vars = dict(files), dict(vars)
    split = make_single_split_polars(
        {Segment.outcome: pl.read_parquet(source / "outc.parquet")}, VARS, 5, 0, 5, 0, seed=17
    )
    source_manifest = tmp_path / "source_manifest.parquet"
    pl.DataFrame(
        [
            {"seed": 17, "repetition": 0, "fold": 0, "split": name, "stay_id": stay_id}
            for name in ("train", "val", "test")
            for stay_id in split[name][Segment.outcome]["stay_id"].to_list()
        ]
    ).write_parquet(source_manifest)
    data, _ = preprocess_data_source_only(
        source,
        target,
        source_split_manifest_path=source_manifest,
        target_split_manifest_path=tmp_path / "target_manifest.parquet",
        file_names=files,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=False,
        vars=vars,
        target_split_seed=19,
    )
    assert files == original_files
    assert vars == original_vars
    assert data[Split.train][Segment.features].columns == data[Split.test][Segment.features].columns


@pytest.mark.parametrize(
    ("source_ids", "target_ids"),
    [(range(12), range(100, 112)), (range(100, 112), range(200, 212))],
    ids=["hirid_to_miiv", "miiv_to_hirid"],
)
def test_source_only_single_lstm_inference_uses_disjoint_target_cohort(tmp_path, source_ids, target_ids):
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)
    source_dir, target_dir = tmp_path / "source", tmp_path / "target"
    write_view(source_dir, source_ids)
    write_view(target_dir, target_ids, test_value=10_000.0)
    source_manifest = tmp_path / "source_manifest.parquet"
    source_data, _ = preprocess_data(
        source_dir,
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=17,
        cv_repetitions=5,
        cv_folds=5,
        repetition_index=0,
        fold_index=0,
        split_manifest_path=source_manifest,
    )
    source_log = tmp_path / "source_log"
    source_log.mkdir()
    train_common(
        source_data,
        log_dir=source_log,
        model=LSTMNet,
        mode=RunMode.classification,
        epochs=1,
        patience=1,
        batch_size=2,
        cpu=True,
        num_workers=0,
        precision=32,
    )
    source_checkpoint = (source_log / "model.ckpt").read_bytes()
    target_data, _ = preprocess_data_source_only(
        source_dir,
        target_dir,
        source_split_manifest_path=source_manifest,
        target_split_manifest_path=tmp_path / "target_manifest.parquet",
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        target_split_seed=19,
    )
    evaluation_log = tmp_path / "evaluation"
    evaluation_log.mkdir()
    result = train_common(
        target_data,
        log_dir=evaluation_log,
        model=LSTMNet,
        mode=RunMode.classification,
        eval_only=True,
        load_weights=True,
        source_dir=source_log,
        source_only_preprocessing=True,
        batch_size=2,
        cpu=True,
        num_workers=0,
        precision=32,
    )
    assert np.isfinite(result)
    assert set(target_data[Split.test][Segment.outcome]["stay_id"]).issubset(set(target_ids))
    assert (source_log / "model.ckpt").read_bytes() == source_checkpoint
    assert (evaluation_log / "test_metrics.json").is_file()
    assert json.loads((evaluation_log / "source_loss_weight_status.json").read_text())["status"] == "restored_unweighted"


@pytest.mark.parametrize("model", [LSTMNet, GRUDNet], ids=["lstm", "grud"])
def test_source_only_mixed_inference_end_to_end(tmp_path, model):
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)
    gin.bind_parameter("GRUDPredictionPolarsDataset.vars", GRUD_VARS)
    gin.bind_parameter("GRUDPredictionPolarsDataset.time_unit", "hours")
    gin.bind_parameter("GRUDNet.hidden_dim", 2)
    gin.bind_parameter("GRUDNet.layer_dim", 1)
    gin.bind_parameter("GRUDNet.num_classes", 2)

    source_root, target_root = tmp_path / "source", tmp_path / "target"
    source_dirs = {frequency: source_root / name for frequency, name in (("1h", "hirid"), ("5min", "hirid_5min"))}
    target_dirs = {frequency: target_root / name for frequency, name in (("1h", "miiv"), ("5min", "miiv_5min"))}
    source_test = source_root / "hirid_15min"
    target_test = target_root / "miiv_15min"
    for path in (*source_dirs.values(), source_test):
        write_view(path, range(12))
    for path in (*target_dirs.values(), target_test):
        write_view(path, range(100, 112), test_value=10_000.0)

    source_manifest = tmp_path / "source_manifest.parquet"
    split = make_single_split_polars(
        {Segment.outcome: pl.read_parquet(source_dirs["1h"] / "outc.parquet")},
        VARS,
        5,
        0,
        5,
        0,
        seed=17,
    )
    pl.DataFrame(
        [
            {"seed": 17, "repetition": 0, "fold": 0, "split": name, "stay_id": stay_id}
            for name in ("train", "val", "test")
            for stay_id in split[name][Segment.outcome]["stay_id"].to_list()
        ]
    ).write_parquet(source_manifest)
    source_data = preprocess_mixed_frequency_data(
        source_dirs,
        test_frequency="15min",
        test_frequency_dir=source_test,
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        split_manifest_path=source_manifest,
        source_split_manifest_path=source_manifest,
    )
    source_log = tmp_path / "source_log"
    source_log.mkdir()
    train_common(
        source_data,
        log_dir=source_log,
        model=model,
        mode=RunMode.classification,
        epochs=1,
        patience=1,
        batch_size=2,
        cpu=True,
        num_workers=0,
        precision=32,
    )
    checkpoint_bytes = (source_log / "model.ckpt").read_bytes()
    target_data, _ = preprocess_mixed_frequency_data_source_only(
        source_dirs,
        target_dirs,
        target_test_frequency="15min",
        target_test_frequency_dir=target_test,
        source_split_manifest_path=source_manifest,
        target_split_manifest_path=tmp_path / "target_manifest.parquet",
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        target_split_seed=19,
    )
    evaluation_log = tmp_path / "evaluation_log"
    evaluation_log.mkdir()
    result = train_common(
        target_data,
        log_dir=evaluation_log,
        model=model,
        mode=RunMode.classification,
        eval_only=True,
        load_weights=True,
        source_dir=source_log,
        source_only_preprocessing=True,
        batch_size=2,
        cpu=True,
        num_workers=0,
        precision=32,
    )
    assert np.isfinite(result)
    assert set(target_data.test["15min"][Segment.outcome]["stay_id"]).issubset(set(range(100, 112)))
    assert (evaluation_log / "test_metrics.json").is_file()
    assert (source_log / "model.ckpt").read_bytes() == checkpoint_bytes


def test_grud_evaluation_recovers_reference_means_from_source_checkpoint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    expected = torch.tensor([1.25, -3.5])
    torch.save({"grud_reference_means": expected}, source / "model.ckpt")
    np.testing.assert_allclose(_source_grud_reference_means(source), expected.numpy())


def test_cli_parses_mixed_frequency_assignments(tmp_path):
    dirs = frequency_dirs(tmp_path)
    args = parse_args(
        [
            "-d",
            str(dirs["1h"]),
            "-t",
            "BinaryClassification",
            "--train-frequency-dirs",
            f"1h={dirs['1h']}",
            f"5min={dirs['5min']}",
            "--test-frequency-dir",
            f"15min={dirs['15min']}",
            "--profile",
            "--profile-interval",
            "0.02",
        ]
    )
    assert set(args.train_frequency_dirs) == {"1h", "5min"}
    assert args.test_frequency == "15min"
    assert args.test_frequency_dir == dirs["15min"].resolve()
    assert args.profile is True and args.profile_interval == 0.02


def test_cli_rejects_invalid_mixed_paths_and_unsupported_options(tmp_path):
    dirs = frequency_dirs(tmp_path)
    valid = [
        "-d",
        str(dirs["1h"]),
        "-t",
        "BinaryClassification",
        "--train-frequency-dirs",
        f"1h={dirs['1h']}",
        f"5min={dirs['5min']}",
        "--test-frequency-dir",
        f"15min={dirs['15min']}",
    ]
    with pytest.raises(SystemExit):
        parse_args(
            [
                "-d", str(dirs["1h"]), "-t", "BinaryClassification",
                "--train-frequency-dirs", f"1h={dirs['1h']}", f"1h={dirs['5min']}",
                "--test-frequency-dir", f"15min={dirs['15min']}",
            ]
        )
    with pytest.raises(SystemExit):
        parse_args([*valid, "--complete-train"])
    with pytest.raises(SystemExit):
        parse_args([*valid, "--load_cache"])
    with pytest.raises(SystemExit):
        parse_args(
            [
                "-d",
                str(dirs["1h"]),
                "-t",
                "BinaryClassification",
                "--split-reference-outcomes-path",
                str(tmp_path / "reference.parquet"),
                "--train-frequency-dirs",
                f"1h={dirs['1h']}",
                f"5min={dirs['5min']}",
                "--test-frequency-dir",
                f"15min={dirs['15min']}",
            ]
        )
    with pytest.raises(SystemExit):
        parse_args(
            [
                "-d",
                str(dirs["1h"]),
                "-t",
                "BinaryClassification",
                "--train-frequency-dirs",
                f"1h={dirs['1h']}",
                f"5min={tmp_path / 'missing'}",
                "--test-frequency-dir",
                f"15min={dirs['15min']}",
            ]
        )
    with pytest.raises(SystemExit):
        parse_args([*valid[:-2]])
    with pytest.raises(SystemExit):
        parse_args([
            "-d", str(dirs["1h"]), "-t", "BinaryClassification",
            "--train-frequency-dirs", f"1h={dirs['1h']}", f"5min={dirs['5min']}",
            "--test-frequency-dir", f"5min={dirs['15min']}",
        ])
    with pytest.raises(SystemExit):
        parse_args([
            "-d", str(dirs["1h"]), "-t", "BinaryClassification",
            "--train-frequency-dirs", f"1h={dirs['1h']}", f"5min={dirs['5min']}",
            "--test-frequency-dir", "15min=",
        ])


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


def test_cross_hospital_target_views_reuse_single_frequency_split_protocol(tmp_path):
    target_dirs = {
        frequency: tmp_path / name
        for frequency, name in (("1h", "miiv"), ("5min", "miiv_5min"), ("15min", "miiv_15min"))
    }
    target_ids = range(100, 112)
    for path in target_dirs.values():
        write_view(path, target_ids)
    manifest = tmp_path / "cross" / "split_manifest.parquet"
    observed = preprocess_mixed_frequency_data(
        {"1h": target_dirs["1h"], "5min": target_dirs["5min"]},
        test_frequency="15min",
        test_frequency_dir=target_dirs["15min"],
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=17,
        cv_repetitions=5,
        cv_folds=5,
        repetition_index=0,
        fold_index=0,
        split_manifest_path=manifest,
    )
    expected = make_single_split_polars(
        {Segment.outcome: pl.DataFrame({"stay_id": list(target_ids), "label": [value % 2 for value in target_ids]})},
        VARS,
        5,
        0,
        5,
        0,
        seed=17,
    )
    for split in (Split.train, Split.val, Split.test):
        expected_ids = set(expected[split][Segment.outcome]["stay_id"].to_list())
        observed_ids = set(
            view_dataset(
                observed.views[split]["15min" if split == Split.test else "1h"], split
            )._stay_order
        )
        assert observed_ids == expected_ids
    assert manifest.exists()


@pytest.mark.parametrize(
    ("training", "test_frequency"),
    [(("1h", "5min"), "15min"), (("1h", "15min"), "5min"), (("5min", "15min"), "1h")],
)
def test_frequency_assignment_combinations_preserve_labels_and_splits(tmp_path, training, test_frequency):
    dirs = frequency_dirs(tmp_path)
    train_dirs = {frequency: dirs[frequency] for frequency in training}
    data = preprocess_mixed_frequency_data(
        train_dirs,
        test_frequency=test_frequency,
        test_frequency_dir=dirs[test_frequency],
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=7,
        cv_repetitions=2,
        cv_folds=2,
    )
    assert tuple(data.train) == training
    assert tuple(data.val) == training
    assert tuple(data.test) == (test_frequency,)
    train_ids = set(view_dataset(data.train[training[0]])._stay_order)
    validation_ids = set(view_dataset(data.val[training[0]], Split.val)._stay_order)
    for frequency in training:
        assert set(view_dataset(data.train[frequency])._stay_order) == train_ids
        assert set(view_dataset(data.val[frequency], Split.val)._stay_order) == validation_ids
    test_ids = set(view_dataset(data.test[test_frequency], Split.test)._stay_order)
    assert train_ids.isdisjoint(test_ids)


def test_seen_frequency_can_be_used_as_the_paired_test_view(tmp_path):
    dirs = frequency_dirs(tmp_path)
    data = preprocess_mixed_frequency_data(
        {"1h": dirs["1h"], "5min": dirs["5min"]},
        test_frequency="1h",
        test_frequency_dir=dirs["1h"],
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=7,
        cv_repetitions=2,
        cv_folds=2,
        allow_test_frequency_overlap=True,
    )
    assert tuple(data.train) == ("1h", "5min")
    assert tuple(data.test) == ("1h",)
    assert set(view_dataset(data.train["1h"])._stay_order).isdisjoint(
        set(view_dataset(data.test["1h"], Split.test)._stay_order)
    )


def test_manifest_preprocessing_uses_saved_partitions_without_random_splitting(tmp_path, monkeypatch):
    dirs = frequency_dirs(tmp_path)
    manifest = tmp_path / "source" / "split_manifest.parquet"
    expected = preprocess(tmp_path / "source_data", manifest=manifest)
    output_manifest = tmp_path / "evaluation" / "split_manifest.parquet"

    def fail_random_split(*args, **kwargs):
        raise AssertionError("manifest-driven preprocessing must not generate a random split")

    monkeypatch.setattr(split_process_data_module, "make_single_split_polars", fail_random_split)
    observed = preprocess_mixed_frequency_data(
        {"1h": dirs["1h"], "5min": dirs["5min"]},
        test_frequency="15min",
        test_frequency_dir=dirs["15min"],
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=999,
        cv_repetitions=2,
        cv_folds=2,
        split_manifest_path=output_manifest,
        source_split_manifest_path=manifest,
    )
    assert output_manifest.read_bytes() == manifest.read_bytes()
    for frequency in ("1h", "5min"):
        assert view_dataset(observed.train[frequency])._stay_order == view_dataset(expected.train[frequency])._stay_order
        assert view_dataset(observed.val[frequency], Split.val)._stay_order == view_dataset(
            expected.val[frequency], Split.val
        )._stay_order
    assert view_dataset(observed.test["15min"], Split.test)._stay_order == view_dataset(
        expected.test["15min"], Split.test
    )._stay_order
    for split in (Split.train, Split.val, Split.test):
        for frequency in observed.views[split]:
            assert observed.views[split][frequency][Segment.features].equals(
                expected.views[split][frequency][Segment.features]
            )


def test_manifest_split_preserves_left_join_placeholders_and_order(tmp_path):
    data = {
        Segment.outcome: pl.DataFrame(
            {"stay_id": range(6), "label": [0, 1, 0, 1, 0, 1]}
        ),
        Segment.dynamic: pl.DataFrame(
            {
                "stay_id": [0, 0, 2, 2, 3, 4, 5],
                "time": [2, 0, 2, 0, 1, 0, 0],
                "x": [20.0, 10.0, 22.0, 21.0, 30.0, 40.0, 50.0],
            }
        ),
        Segment.static: pl.DataFrame(
            {"stay_id": [0, 1, 3, 4, 5], "age": [40.0, 41.0, 43.0, 44.0, 45.0]}
        ),
    }
    expected = make_single_split_polars(data, VARS, 2, 0, 2, 0, seed=7)
    rows = [
        {
            "seed": 7,
            "repetition": 0,
            "fold": 0,
            "split": split,
            "stay_id": stay_id,
        }
        for split in (Split.train, Split.val, Split.test)
        for stay_id in expected[split][Segment.outcome]["stay_id"].to_list()
    ]
    manifest = tmp_path / "split_manifest.parquet"
    pl.DataFrame(rows).write_parquet(manifest)
    observed = make_manifest_split_polars(data, VARS, manifest, expected_repetition=0, expected_fold=0)

    for split in (Split.train, Split.val, Split.test):
        for segment in data:
            assert observed[split][segment].equals(expected[split][segment])
    dynamic_split = next(split for split in (Split.train, Split.val, Split.test) if 1 in expected[split][Segment.outcome]["stay_id"])
    static_split = next(split for split in (Split.train, Split.val, Split.test) if 2 in expected[split][Segment.outcome]["stay_id"])
    assert observed[dynamic_split][Segment.dynamic].filter(pl.col("stay_id") == 1).height == 1
    assert observed[dynamic_split][Segment.dynamic].filter(pl.col("stay_id") == 1)["x"].null_count() == 1
    assert observed[static_split][Segment.static].filter(pl.col("stay_id") == 2).height == 1
    assert observed[static_split][Segment.static].filter(pl.col("stay_id") == 2)["age"].null_count() == 1
    ordering_split = next(split for split in (Split.train, Split.val, Split.test) if 0 in expected[split][Segment.outcome]["stay_id"])
    assert observed[ordering_split][Segment.dynamic].filter(pl.col("stay_id") == 0)["time"].to_list() == [0, 2]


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


def test_label_swap_with_unchanged_class_counts_is_rejected(tmp_path):
    dirs = frequency_dirs(tmp_path)
    outcome = pl.read_parquet(dirs["5min"] / "outc.parquet").with_columns(
        pl.when(pl.col("stay_id").is_in([2, 3]))
        .then(1 - pl.col("label"))
        .otherwise(pl.col("label"))
        .alias("label")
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


def test_mixed_preprocessing_accepts_existing_train_size_argument(tmp_path):
    data = preprocess(tmp_path / "train_size", train_size=0.75)
    assert data.train["1h"][Segment.outcome].height > data.test["15min"][Segment.outcome].height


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


def synthetic_grud_view(
    lengths: list[int],
    labels=(0, 0, 0, 1),
    offset=0.0,
    time_step=1.0,
    missing_timesteps=(1,),
):
    features = []
    for stay_id, length in enumerate(lengths):
        for timestep in range(length):
            missing = float(timestep in missing_timesteps and stay_id % 2 == 0)
            features.append(
                {
                    "stay_id": stay_id,
                    "time": float(timestep) * time_step,
                    "x": offset + stay_id * 10.0 + timestep,
                    "MissingIndicator_x": missing,
                    "age": 40.0 + stay_id,
                }
            )
    outcomes = [{"stay_id": stay_id, "label": labels[stay_id]} for stay_id in range(len(lengths))]
    return {Split.train: {Segment.features: pl.DataFrame(features), Segment.outcome: pl.DataFrame(outcomes)}}


def mixed_dataset():
    views = {
        "1h": PredictionPolarsDataset(synthetic_view([2, 2, 2, 2]), vars={**VARS, "STATIC": []}, ram_cache=False),
        "5min": PredictionPolarsDataset(synthetic_view([4, 4, 4, 4]), vars={**VARS, "STATIC": []}, ram_cache=False),
    }
    return MixedFrequencyDataset(views)


def test_mixed_dataset_checks_and_caches_equal_class_weights():
    dataset = mixed_dataset()
    assert dataset.get_balance() == [1.0, 1.0]
    assert dataset.get_balance() == [1.0, 1.0]


def test_mixed_dataset_rejects_different_class_weights():
    views = {
        "1h": PredictionPolarsDataset(
            synthetic_view([2, 2, 2, 2], labels=(0, 0, 0, 1)), vars={**VARS, "STATIC": []}, ram_cache=False
        ),
        "5min": PredictionPolarsDataset(
            synthetic_view([4, 4, 4, 4], labels=(0, 1, 1, 1)), vars={**VARS, "STATIC": []}, ram_cache=False
        ),
    }
    dataset = MixedFrequencyDataset(views)
    with pytest.raises(ValueError, match="class weights differ"):
        dataset.get_balance()


def test_mixed_grud_padding_and_training_only_reference_means():
    train_views = {
        "1h": GRUDPredictionPolarsDataset(
            synthetic_grud_view([2, 2, 2, 2], offset=0.0),
            split=Split.train,
            vars=GRUD_VARS,
            time_unit="hours",
            ram_cache=False,
        ),
        "5min": GRUDPredictionPolarsDataset(
            synthetic_grud_view([4, 4, 4, 4], offset=100.0),
            split=Split.train,
            vars=GRUD_VARS,
            time_unit="hours",
            ram_cache=False,
        ),
    }
    mixed = MixedFrequencyDataset(train_views)
    inputs, labels, prediction_mask = mixed[(0, 0)]
    values, observed, elapsed, static, sequence_mask = inputs

    assert values.shape == observed.shape == elapsed.shape == (4, 1)
    assert static.shape == (1,)
    assert sequence_mask.tolist() == [True, True, False, False]
    assert observed[2:].tolist() == [[0.0], [0.0]]
    assert elapsed[2:].tolist() == [[0.0], [0.0]]
    assert prediction_mask.tolist() == [False, True, False, False]
    assert labels[2:].tolist() == [-1.0, -1.0]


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

    class PairDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, index):
            return torch.tensor(index)

    def collect_epochs(seed):
        sampler = MixedFrequencyPairSampler(mixed_dataset(), seed=seed)
        loader = DataLoader(PairDataset(), batch_size=2, sampler=sampler, num_workers=2, drop_last=False)
        first_epoch = torch.cat([batch for batch in loader]).tolist()
        second_epoch = torch.cat([batch for batch in loader]).tolist()
        return first_epoch, second_epoch, sampler.epoch_seeds

    assert collect_epochs(23) == collect_epochs(23)
    assert collect_epochs(23)[2] == [23, 1_000_026]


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
    train_dirs = {"1h": dirs["1h"], "5min": dirs["5min"]}
    data = preprocess_mixed_frequency_data(
        train_dirs,
        test_frequency="15min",
        test_frequency_dir=dirs["15min"],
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
        batch_size=3,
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


def test_lightning_val_loss_uses_batched_weighted_cross_entropy():
    torch.manual_seed(13)
    labels = (0, 0, 1, 0)
    dataset = MixedFrequencyDataset(
        {
            "1h": PredictionPolarsDataset(
                synthetic_view([2, 2, 2, 2], labels=labels), vars={**VARS, "STATIC": []}, ram_cache=False
            ),
            "5min": PredictionPolarsDataset(
                synthetic_view([4, 3, 4, 3], labels=labels), vars={**VARS, "STATIC": []}, ram_cache=False
            ),
        }
    )
    loader = DataLoader(
        dataset,
        batch_size=3,
        sampler=MixedFrequencyValidationSampler(dataset),
        drop_last=False,
    )
    assert any(
        len(set(labels_tensor[mask].tolist())) == 2
        for _, labels_tensor, mask in loader
    )
    weights = torch.tensor(dataset.get_balance(), dtype=torch.float32)
    assert weights.tolist() == pytest.approx([2.0 / 3.0, 2.0])
    model = LSTMNet(
        input_size=next(iter(loader))[0].shape,
        hidden_dim=2,
        layer_dim=1,
        num_classes=2,
        run_mode=RunMode.classification,
        epochs=1,
        loss=F.cross_entropy,
    )
    model.set_weight("balanced", dataset)
    expected_total = 0.0
    unweighted_total = 0.0
    expected_predictions = []
    expected_targets = []
    model.eval()
    with torch.no_grad():
        for values, labels_tensor, mask in loader:
            output = model(values)
            prediction = output[mask]
            target = labels_tensor[mask].long()
            expected_total += F.cross_entropy(prediction, target, weight=weights).item() * values.shape[0]
            unweighted_total += F.cross_entropy(prediction, target).item() * values.shape[0]
            expected_predictions.extend(torch.softmax(prediction, dim=-1)[:, 1].tolist())
            expected_targets.extend(target.tolist())
    expected = expected_total / len(dataset) / len(dataset.frequencies)
    unweighted = unweighted_total / len(dataset) / len(dataset.frequencies)
    assert expected != pytest.approx(unweighted)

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
    assert len(expected_predictions) == len(expected_targets) == 8
    from sklearn.metrics import average_precision_score, roc_auc_score
    from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

    assert float(trainer.callback_metrics["val/AUC"]) == pytest.approx(
        roc_auc_score(expected_targets, expected_predictions), rel=1e-6, abs=1e-6
    )
    assert float(trainer.callback_metrics["val/PR"]) == pytest.approx(
        average_precision_score(expected_targets, expected_predictions), rel=1e-6, abs=1e-6
    )
    assert EarlyStopping(monitor="val/loss").monitor == ModelCheckpoint(
        monitor="val/loss"
    ).monitor == "val/loss"


def test_mixed_train_common_cpu_smoke(tmp_path, monkeypatch):
    gin.clear_config()
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)
    data = preprocess(tmp_path)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    from icu_benchmarks.models import train as train_module

    captured = {}
    original_trainer_factory = train_module.Trainer

    def capture_trainer(*args, **kwargs):
        trainer = original_trainer_factory(*args, **kwargs)
        captured["trainer"] = trainer
        return trainer

    original_test = Trainer.test

    def capture_test(trainer, *args, **kwargs):
        captured["test_ckpt_path"] = kwargs.get("ckpt_path")
        return original_test(trainer, *args, **kwargs)

    monkeypatch.setattr(train_module, "Trainer", capture_trainer)
    monkeypatch.setattr(Trainer, "test", capture_test)
    observed_sampler_epochs = []
    original_iter = MixedFrequencyPairSampler.__iter__

    def record_sampler_epoch(sampler):
        observed_sampler_epochs.append(sampler.epoch)
        return original_iter(sampler)

    monkeypatch.setattr(MixedFrequencyPairSampler, "__iter__", record_sampler_epoch)
    result = train_common(
        data,
        log_dir=log_dir,
        model=LSTMNet,
        mode=RunMode.classification,
        epochs=2,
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
    assert observed_sampler_epochs[0] == 0
    callbacks = captured["trainer"].callbacks
    early_stopping = next(callback for callback in callbacks if isinstance(callback, EarlyStopping))
    checkpoint = next(callback for callback in callbacks if isinstance(callback, ModelCheckpoint))
    assert early_stopping.monitor == "val/loss"
    assert checkpoint.monitor == "val/loss"
    assert checkpoint.mode == "min"
    assert Path(checkpoint.best_model_path) == log_dir / "model.ckpt"
    assert checkpoint.best_model_score is not None
    assert captured["test_ckpt_path"] == "best"
    saved_checkpoint = torch.load(log_dir / "model.ckpt", map_location="cpu", weights_only=False)
    saved_callback_states = saved_checkpoint["callbacks"].values()
    saved_model_checkpoint_state = next(
        state
        for state in saved_callback_states
        if state.get("monitor") == "val/loss" and state.get("best_model_score") is not None
    )
    assert saved_model_checkpoint_state["best_model_path"] == str(log_dir / "model.ckpt")
    assert float(saved_model_checkpoint_state["best_model_score"]) == pytest.approx(
        float(checkpoint.best_model_score)
    )
    assert any(
        state.get("monitor") == "val/loss"
        and state.get("best_model_score") is not None
        for state in saved_callback_states
    )


def test_manifest_checkpoint_evaluation_cpu_smoke(tmp_path):
    gin.clear_config()
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)
    source_manifest = tmp_path / "source" / "split_manifest.parquet"
    source_data = preprocess(tmp_path / "source_data", manifest=source_manifest)
    source_log = tmp_path / "source_log"
    source_log.mkdir()
    train_common(
        source_data,
        log_dir=source_log,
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

    evaluation_manifest = tmp_path / "evaluation" / "split_manifest.parquet"
    evaluation_dirs = frequency_dirs(tmp_path / "evaluation_data")
    evaluation_data = preprocess_mixed_frequency_data(
        {"1h": evaluation_dirs["1h"], "5min": evaluation_dirs["5min"]},
        test_frequency="15min",
        test_frequency_dir=evaluation_dirs["15min"],
        file_names=FILES,
        preprocessor=PolarsClassificationPreprocessor,
        use_static=True,
        vars=VARS,
        seed=999,
        cv_repetitions=2,
        cv_folds=2,
        split_manifest_path=evaluation_manifest,
        source_split_manifest_path=source_manifest,
    )
    evaluation_log = tmp_path / "evaluation_log"
    evaluation_log.mkdir()
    source_checkpoint_bytes = (source_log / "model.ckpt").read_bytes()
    result = train_common(
        evaluation_data,
        log_dir=evaluation_log,
        model=LSTMNet,
        mode=RunMode.classification,
        eval_only=True,
        load_weights=True,
        source_dir=source_log,
        batch_size=2,
        cpu=True,
        num_workers=0,
        ram_cache=False,
        persistent_workers=False,
        precision=32,
        mixed_seed=999,
        source_only_preprocessing=True,
    )
    assert np.isfinite(result)
    assert (evaluation_log / "test_metrics.json").exists()
    assert evaluation_manifest.read_bytes() == source_manifest.read_bytes()
    assert (source_log / "model.ckpt").read_bytes() == source_checkpoint_bytes


def test_train_common_restores_an_earlier_best_checkpoint(tmp_path, monkeypatch):
    gin.clear_config()
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)
    data = preprocess(tmp_path)
    log_dir = tmp_path / "best_checkpoint"
    log_dir.mkdir()
    from icu_benchmarks.models import train as train_module
    from icu_benchmarks.models.wrappers import DLPredictionWrapper

    original_step_fn = DLPredictionWrapper.step_fn
    original_trainer_factory = train_module.Trainer
    original_fit = Trainer.fit
    original_test = Trainer.test
    captured = {}

    def controlled_step(model, element, step_prefix=""):
        if step_prefix == "val" and not model.trainer.sanity_checking:
            loss = torch.tensor(0.1 if model.current_epoch == 0 else 1.0, device=model.device)
            model.log("val/loss", loss, on_step=False, on_epoch=True, sync_dist=True)
            return loss
        if step_prefix == "test":
            loss = model.rnn.weight_ih_l0.flatten()[0].square()
            model.log("test/loss", loss, on_step=False, on_epoch=True, sync_dist=True)
            return loss
        return original_step_fn(model, element, step_prefix)

    def capture_trainer(*args, **kwargs):
        trainer = original_trainer_factory(*args, **kwargs)
        captured["trainer"] = trainer
        return trainer

    def capture_fit(trainer, *args, **kwargs):
        result = original_fit(trainer, *args, **kwargs)
        captured["final_epoch"] = trainer.current_epoch
        captured["final_state"] = {
            name: value.detach().clone() for name, value in trainer.lightning_module.state_dict().items()
        }
        return result

    def capture_test(trainer, *args, **kwargs):
        captured["test_dataloader"] = kwargs.get("dataloaders", args[0] if args else None)
        result = original_test(trainer, *args, **kwargs)
        if kwargs.get("ckpt_path") == "best":
            captured["best_test_result"] = result
            captured["best_test_weight"] = trainer.lightning_module.rnn.weight_ih_l0.flatten()[0].detach().clone()
        return result

    monkeypatch.setattr(DLPredictionWrapper, "step_fn", controlled_step)
    monkeypatch.setattr(train_module, "Trainer", capture_trainer)
    monkeypatch.setattr(Trainer, "fit", capture_fit)
    monkeypatch.setattr(Trainer, "test", capture_test)

    result = train_common(
        data,
        log_dir=log_dir,
        model=LSTMNet,
        mode=RunMode.classification,
        epochs=2,
        patience=3,
        batch_size=2,
        cpu=True,
        num_workers=0,
        ram_cache=False,
        persistent_workers=False,
        precision=32,
        mixed_seed=19,
    )

    best_checkpoint = torch.load(log_dir / "model.ckpt", map_location="cpu", weights_only=False)
    best_weight = best_checkpoint["state_dict"]["rnn.weight_ih_l0"].flatten()[0]
    final_weight = captured["final_state"]["rnn.weight_ih_l0"].flatten()[0]
    assert best_checkpoint["epoch"] == 0
    assert captured["final_epoch"] == 2
    assert not torch.equal(best_weight, final_weight)
    assert captured["best_test_weight"] == best_weight
    assert captured["best_test_result"][0]["test/loss"] == pytest.approx(float(result))
    assert captured["test_dataloader"] is not None

    captured["trainer"].lightning_module.load_state_dict(captured["final_state"])
    final_test = original_test(
        captured["trainer"],
        model=captured["trainer"].lightning_module,
        dataloaders=captured["test_dataloader"],
        ckpt_path=None,
        verbose=False,
    )
    assert final_test[0]["test/loss"] != pytest.approx(captured["best_test_result"][0]["test/loss"])


def test_source_mixed_config_requires_target_frequency_directories(tmp_path):
    gin.bind_parameter(
        "execute_repeated_cv.frequency_data_dirs",
        {"1h": str(tmp_path / "old_1h"), "5min": str(tmp_path / "old_5min"), "15min": str(tmp_path / "old_15min")},
    )
    args = SimpleNamespace(train_frequency_dirs=None, test_frequency_dir=None)
    with pytest.raises(ValueError, match="mixed-frequency assignments"):
        run_module._bind_mixed_frequency_assignments(args, source_config_loaded=True)


def test_source_mixed_config_accepts_explicit_target_directories(tmp_path):
    gin.bind_parameter(
        "execute_repeated_cv.frequency_data_dirs",
        {"1h": str(tmp_path / "old_1h"), "5min": str(tmp_path / "old_5min"), "15min": str(tmp_path / "old_15min")},
    )
    target = {frequency: tmp_path / frequency for frequency in ("1h", "5min", "15min")}
    run_module._bind_mixed_frequency_assignments(
        SimpleNamespace(
            train_frequency_dirs={"1h": target["1h"], "5min": target["5min"]},
            test_frequency="15min",
            test_frequency_dir=target["15min"],
        ),
        source_config_loaded=True,
    )
    assert run_module._configured_mixed_frequency_assignments() == (
        {"1h": str(target["1h"]), "5min": str(target["5min"])},
        "15min",
        str(target["15min"]),
    )


def test_single_frequency_cv_dispatch_remains_unchanged(tmp_path, monkeypatch):
    calls = {}

    def fake_preprocess(data_dir, **kwargs):
        calls["preprocess"] = (data_dir, kwargs)
        return {"legacy": True}, "target-transform"

    def fake_train(data, **kwargs):
        calls["train"] = (data, kwargs)
        return 2.5

    monkeypatch.setattr(cross_validation_module, "preprocess_data", fake_preprocess)
    monkeypatch.setattr(cross_validation_module, "train_common", fake_train)
    monkeypatch.setattr(cross_validation_module, "seed_everything", lambda *args, **kwargs: None)

    result = cross_validation_module.execute_repeated_cv(
        tmp_path / "single_frequency",
        tmp_path / "logs",
        seed=17,
        cv_repetitions=1,
        cv_folds=1,
        cv_repetitions_to_train=1,
        cv_folds_to_train=1,
        mode=RunMode.classification,
        cpu=True,
    )
    assert result == 2.5
    assert calls["preprocess"][1]["split_manifest_path"].name == "split_manifest.parquet"
    assert calls["train"][0] == {"legacy": True}
    assert calls["train"][1]["target_transform"] == "target-transform"


def test_default_unscoped_preprocessor_macro_works_in_mixed_cv(tmp_path, monkeypatch):
    gin.parse_config("preprocess.preprocessor = @base_classification_preprocessor")
    gin.bind_parameter("preprocess.file_names", FILES)
    gin.bind_parameter("preprocess.vars", VARS)
    gin.bind_parameter("preprocess.use_static", True)
    calls = {}

    def fake_preprocess(data_dirs, **kwargs):
        calls["preprocess"] = (data_dirs, kwargs)
        return {"synthetic": True}

    def fake_train(data, **kwargs):
        calls["train"] = (data, kwargs)
        return 0.0

    monkeypatch.setattr(cross_validation_module, "preprocess_mixed_frequency_data", fake_preprocess)
    monkeypatch.setattr(cross_validation_module, "train_common", fake_train)
    frequency_dirs = {frequency: tmp_path / frequency for frequency in ("1h", "5min", "15min")}

    result = cross_validation_module.execute_repeated_cv(
        tmp_path / "target",
        tmp_path / "logs",
        seed=17,
        cv_repetitions=1,
        cv_folds=1,
        cv_repetitions_to_train=1,
        cv_folds_to_train=1,
        mode=RunMode.classification,
        cpu=True,
        train_frequency_dirs={"1h": frequency_dirs["1h"], "5min": frequency_dirs["5min"]},
        test_frequency="15min",
        test_frequency_dir=frequency_dirs["15min"],
    )

    assert result == 0.0
    assert calls["preprocess"][1]["preprocessor"] is PolarsClassificationPreprocessor
    assert calls["train"][0] == {"synthetic": True}


def test_profile_writes_cpu_fold_output_without_changing_results_or_epochs(tmp_path, monkeypatch):
    data = preprocess(tmp_path / "data")
    monkeypatch.setattr(cross_validation_module, "preprocess_mixed_frequency_data", lambda *args, **kwargs: data)
    gin.bind_parameter("preprocess.file_names", FILES)
    gin.bind_parameter("preprocess.preprocessor", PolarsClassificationPreprocessor)
    gin.bind_parameter("preprocess.use_static", True)
    gin.bind_parameter("preprocess.vars", VARS)
    gin.bind_parameter("CommonPolarsDataset.vars", VARS)
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("train_common.model", LSTMNet)
    gin.bind_parameter("train_common.epochs", 2)
    gin.bind_parameter("train_common.batch_size", 2)
    gin.bind_parameter("train_common.num_workers", 0)
    gin.bind_parameter("train_common.ram_cache", False)
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)

    observed_epochs = []
    original_iter = MixedFrequencyPairSampler.__iter__

    def record_sampler_epoch(sampler):
        observed_epochs.append(sampler.epoch)
        return original_iter(sampler)

    monkeypatch.setattr(MixedFrequencyPairSampler, "__iter__", record_sampler_epoch)
    frequency_dirs = {frequency: tmp_path / frequency for frequency in ("1h", "5min", "15min")}

    def run_once(log_dir, profile):
        return cross_validation_module.execute_repeated_cv(
            tmp_path / "target",
            log_dir,
            seed=29,
            cv_repetitions=1,
            cv_folds=1,
            cv_repetitions_to_train=1,
            cv_folds_to_train=1,
            mode=RunMode.classification,
            cpu=True,
            train_frequency_dirs={"1h": frequency_dirs["1h"], "5min": frequency_dirs["5min"]},
            test_frequency="15min",
            test_frequency_dir=frequency_dirs["15min"],
            profile=profile,
            profile_interval_seconds=0.01,
        )

    unprofiled_result = run_once(tmp_path / "unprofiled", False)
    assert observed_epochs == [0, 1]
    assert not (tmp_path / "unprofiled" / "repetition_0" / "fold_0" / "profile.json").exists()
    observed_epochs.clear()
    profiled_result = run_once(tmp_path / "profiled", True)
    assert observed_epochs == [0, 1]
    assert profiled_result == pytest.approx(unprofiled_result, rel=1e-6, abs=1e-6)

    profile_path = tmp_path / "profiled" / "repetition_0" / "fold_0" / "profile.json"
    profile = json.loads(profile_path.read_text())
    assert profile["configuration"]["enabled"] is True
    assert profile["existing_fold_timings"]["unit"] == "seconds"
    assert {phase["phase"] for phase in profile["phase_timings"]} == {"train", "validation", "test"}
    assert all(phase["wall_time_seconds"] >= 0 for phase in profile["phase_timings"])
    assert profile["memory"]["unit"] == "bytes"
    assert profile["memory"]["peak_aggregate_rss"] > 0
    assert isinstance(profile["gpu"]["available"], bool)
    if profile["gpu"]["available"]:
        assert profile["gpu"]["peak_allocated"] is not None
        assert profile["gpu"]["peak_reserved"] is not None


def test_train_common_consumes_expected_mixed_frequency_representations(tmp_path, monkeypatch):
    """Check actual Lightning batches, including the incomplete final train batch."""

    n_patients = 5
    lengths = {"1h": 2, "5min": 4, "15min": 3}
    frequency_codes = {"1h": 1, "5min": 5, "15min": 15}
    split_views = {}
    for split in (Split.train, Split.val, Split.test):
        frequencies = ("1h", "5min") if split != Split.test else ("15min",)
        split_views[split] = {}
        for frequency in frequencies:
            length = lengths[frequency]
            code = frequency_codes[frequency]
            features = [
                {
                    "stay_id": patient,
                    "time": timestep,
                    # Encodes patient and frequency in the actual model input.
                    "x": float(patient * 1000 + code * 100 + timestep),
                }
                for patient in range(n_patients)
                for timestep in range(length)
            ]
            outcomes = [{"stay_id": patient, "label": patient % 2} for patient in range(n_patients)]
            split_views[split][frequency] = {
                Segment.features: pl.DataFrame(features),
                Segment.outcome: pl.DataFrame(outcomes),
            }
    data = MixedFrequencyData(split_views)

    records = []
    from icu_benchmarks.models.wrappers import DLPredictionWrapper

    original_step_fn = DLPredictionWrapper.step_fn

    def record_model_input(model, element, step_prefix=""):
        if step_prefix in ("train", "val", "test") and not (
            step_prefix == "val" and model.trainer.sanity_checking
        ):
            values, labels, mask = element
            for row in range(values.shape[0]):
                label_positions = torch.where(mask[row])[0].tolist()
                first_value = int(round(float(values[row, 0, 0].item())))
                if step_prefix == "test":
                    patient = (first_value - 1500) // 1000
                    frequency = 15
                else:
                    patient = first_value // 1000
                    frequency = (first_value % 1000) // 100
                records.append(
                    {
                        "split": step_prefix,
                        "epoch": int(model.current_epoch),
                        "patient": patient,
                        "frequency": frequency,
                        "shape": tuple(values[row].shape),
                        "label_positions": label_positions,
                        "label_count": int(mask[row].sum().item()),
                        "masked_labels": labels[row, mask[row]].tolist(),
                        "batch_size": int(values.shape[0]),
                    }
                )
        return original_step_fn(model, element, step_prefix)

    monkeypatch.setattr(DLPredictionWrapper, "step_fn", record_model_input)
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    gin.bind_parameter("CommonPolarsDataset.vars", {**VARS, "STATIC": []})
    gin.bind_parameter("LSTMNet.hidden_dim", 2)
    gin.bind_parameter("LSTMNet.layer_dim", 1)
    gin.bind_parameter("LSTMNet.num_classes", 2)

    def run_once(log_dir):
        torch.manual_seed(101)
        records.clear()
        log_dir.mkdir(parents=True)
        result = train_common(
            data,
            log_dir=log_dir,
            model=LSTMNet,
            mode=RunMode.classification,
            epochs=2,
            patience=2,
            batch_size=4,  # Five patients => an intentionally incomplete final train batch.
            cpu=True,
            num_workers=0,
            ram_cache=False,
            persistent_workers=False,
            precision=32,
            mixed_seed=37,
        )
        return result, list(records)

    first_result, first_records = run_once(tmp_path / "run_1")
    second_result, second_records = run_once(tmp_path / "run_2")
    assert np.isfinite(first_result) and second_result == pytest.approx(first_result)
    assert second_records == first_records

    for split, expected_per_epoch in (("train", n_patients), ("val", 2 * n_patients)):
        for epoch in (0, 1):
            observed = [
                record for record in first_records if record["split"] == split and record["epoch"] == epoch
            ]
            assert len(observed) == expected_per_epoch
            assert all(record["shape"] == (4, 1) for record in observed)
            assert all(record["label_count"] == 1 for record in observed)
            assert all(record["masked_labels"] in ([0], [1]) for record in observed)

    for epoch in (0, 1):
        train = [record for record in first_records if record["split"] == "train" and record["epoch"] == epoch]
        train_pairs = [(record["patient"], record["frequency"]) for record in train]
        assert sorted(record["patient"] for record in train) == list(range(n_patients))
        assert len(set(train_pairs)) == n_patients
        assert all(record["frequency"] in (1, 5) for record in train)
        assert all(
            record["label_positions"] == [1 if record["frequency"] == 1 else 3]
            for record in train
        )
        assert sorted(record["batch_size"] for record in train) == [1, 4, 4, 4, 4]

        validation = [
            record for record in first_records if record["split"] == "val" and record["epoch"] == epoch
        ]
        validation_pairs = [(record["patient"], record["frequency"]) for record in validation]
        assert validation_pairs == [
            (patient, frequency) for patient in range(n_patients) for frequency in (1, 5)
        ]
        assert all(record["label_positions"] == [1 if record["frequency"] == 1 else 3] for record in validation)
        assert sorted(record["batch_size"] for record in validation) == [2, 2, 4, 4, 4, 4, 4, 4, 4, 4]

    test_records = [record for record in first_records if record["split"] == "test"]
    assert len(test_records) == n_patients
    assert sorted(record["patient"] for record in test_records) == list(range(n_patients))
    assert {record["frequency"] for record in test_records} == {15}
    assert {record["batch_size"] for record in test_records} == {n_patients}
    assert all(record["shape"] == (3, 1) for record in test_records)
    assert all(record["label_positions"] == [2] and record["label_count"] == 1 for record in test_records)


def test_mixed_grud_train_common_uses_shared_means_and_batched_evaluation(tmp_path, monkeypatch):
    labels = (0, 0, 0, 1)
    lengths = {"1h": [2, 2, 2, 2], "5min": [4, 3, 4, 3], "15min": [3, 3, 3, 3]}
    offsets = {"1h": 0.0, "5min": 100.0}
    time_steps = {"1h": 1.0, "5min": 1.0 / 12.0, "15min": 1.0 / 4.0}

    def make_data(validation_offset, test_offset):
        split_views = {}
        for split in (Split.train, Split.val, Split.test):
            frequencies = ("1h", "5min") if split != Split.test else ("15min",)
            split_views[split] = {
                frequency: synthetic_grud_view(
                    lengths[frequency],
                    labels=labels,
                    offset=(
                        offsets.get(frequency, 200.0)
                        + (0.0 if split == Split.train else validation_offset if split == Split.val else test_offset)
                    ),
                    time_step=time_steps[frequency],
                    missing_timesteps=(1, 2),
                )[Split.train]
                for frequency in frequencies
            }
        return MixedFrequencyData(split_views)

    one_hour_observed = [
        offsets["1h"] + patient * 10.0 + timestep
        for patient, length in enumerate(lengths["1h"])
        for timestep in range(length)
        if not (patient % 2 == 0 and timestep in (1, 2))
    ]
    five_min_observed = [
        offsets["5min"] + patient * 10.0 + timestep
        for patient, length in enumerate(lengths["5min"])
        for timestep in range(length)
        if not (patient % 2 == 0 and timestep in (1, 2))
    ]
    expected_means = np.array(
        [sum(one_hour_observed + five_min_observed) / len(one_hour_observed + five_min_observed)],
        dtype=np.float32,
    )
    assert expected_means.tolist() == pytest.approx([79.625])

    gin.bind_parameter("GRUDPredictionPolarsDataset.vars", GRUD_VARS)
    gin.bind_parameter("GRUDPredictionPolarsDataset.time_unit", "hours")
    gin.bind_parameter("GRUDNet.hidden_dim", 3)
    gin.bind_parameter("GRUDNet.layer_dim", 1)
    gin.bind_parameter("GRUDNet.num_classes", 2)
    gin.bind_parameter("DLPredictionWrapper.loss", F.cross_entropy)
    from icu_benchmarks.models.wrappers import DLPredictionWrapper

    records = []
    observed_means = []
    input_offsets = {"train": 0.0, "val": 300.0, "test": 600.0}
    original_step_fn = DLPredictionWrapper.step_fn
    original_init = GRUDPredictionPolarsDataset.__init__

    def record_model_input(model, element, step_prefix=""):
        if step_prefix in ("train", "val", "test") and not (
            step_prefix == "val" and model.trainer.sanity_checking
        ):
            inputs, labels_tensor, mask = element
            values, observed, elapsed, static, sequence_mask = inputs
            for row in range(values.shape[0]):
                first_value = float(values[row, 0, 0].item())
                offset = input_offsets[step_prefix]
                relative = int(round(first_value - offset))
                patient = int(round(float(static[row, 0].item()) - 40.0))
                frequency = 1 if relative - patient * 10 < 100 else 5 if relative - patient * 10 < 200 else 15
                records.append(
                    {
                        "split": step_prefix,
                        "epoch": int(model.current_epoch),
                        "patient": patient,
                        "frequency": frequency,
                        "shape": tuple(values[row].shape),
                        "label_positions": torch.where(mask[row])[0].tolist(),
                        "label_count": int(mask[row].sum().item()),
                        "masked_labels": labels_tensor[row, mask[row]].tolist(),
                        "sequence_positions": torch.where(sequence_mask[row])[0].tolist(),
                        "elapsed": elapsed[row, :, 0].tolist(),
                        "observed": observed[row, :, 0].tolist(),
                        "batch_size": int(values.shape[0]),
                    }
                )
        return original_step_fn(model, element, step_prefix)

    def record_init(dataset, *args, **kwargs):
        observed_means.append(kwargs.get("reference_means"))
        return original_init(dataset, *args, **kwargs)

    monkeypatch.setattr(DLPredictionWrapper, "step_fn", record_model_input)
    monkeypatch.setattr(GRUDPredictionPolarsDataset, "__init__", record_init)

    def run_once(log_dir, validation_offset, test_offset):
        torch.manual_seed(101)
        records.clear()
        observed_means.clear()
        input_offsets.update(val=validation_offset, test=test_offset)
        log_dir.mkdir(parents=True)
        result = train_common(
            make_data(validation_offset=validation_offset, test_offset=test_offset),
            log_dir=log_dir,
            model=GRUDNet,
            mode=RunMode.classification,
            epochs=2,
            patience=2,
            batch_size=3,
            cpu=True,
            num_workers=0,
            ram_cache=False,
            persistent_workers=False,
            precision=32,
            mixed_seed=37,
        )
        checkpoint = torch.load(log_dir / "model.ckpt", map_location="cpu", weights_only=False)
        return result, list(records), list(observed_means), checkpoint

    first_result, first_records, first_means, first_checkpoint = run_once(
        tmp_path / "grud_1", validation_offset=300.0, test_offset=600.0
    )
    second_result, second_records, second_means, second_checkpoint = run_once(
        tmp_path / "grud_2", validation_offset=3000.0, test_offset=6000.0
    )

    assert np.isfinite(first_result) and np.isfinite(second_result)
    assert len(first_means) == len(second_means) == 5
    assert all(mean is not None and np.allclose(mean, expected_means) for mean in first_means + second_means)
    assert np.allclose(first_checkpoint["state_dict"]["reference_means"].numpy(), expected_means)
    assert np.allclose(second_checkpoint["state_dict"]["reference_means"].numpy(), expected_means)

    def assert_physical_elapsed(record):
        valid_length = len(record["sequence_positions"])
        step = time_steps[{1: "1h", 5: "5min", 15: "15min"}[record["frequency"]]]
        expected_elapsed = []
        last_observation = 0.0
        for index, observed in enumerate(record["observed"][:valid_length]):
            timestamp = index * step
            expected_elapsed.append(timestamp - last_observation)
            if observed > 0.5:
                last_observation = timestamp
        assert record["elapsed"][:valid_length] == pytest.approx(
            expected_elapsed
        )
        assert record["elapsed"][valid_length:] == pytest.approx([0.0] * (len(record["elapsed"]) - valid_length))
        assert record["observed"][valid_length:] == [0.0] * (len(record["observed"]) - valid_length)
        if record["patient"] == 0:
            assert record["observed"][:valid_length] == [
                0.0 if index in (1, 2) else 1.0 for index in range(valid_length)
            ]

    for epoch in (0, 1):
        train_records = [r for r in first_records if r["split"] == "train" and r["epoch"] == epoch]
        assert len(train_records) == len(labels)
        assert sorted(r["patient"] for r in train_records) == list(range(len(labels)))
        assert len({(r["patient"], r["frequency"]) for r in train_records}) == len(labels)
        assert {r["frequency"] for r in train_records} <= {1, 5}
        assert sorted(r["batch_size"] for r in train_records) == [1, 3, 3, 3]
        assert all(r["label_count"] == 1 for r in train_records)
        assert all(r["sequence_positions"] == [0, 1] for r in train_records if r["frequency"] == 1)
        assert all(r["sequence_positions"][:2] == [0, 1] for r in train_records if r["frequency"] == 5)
        for record in train_records:
            assert_physical_elapsed(record)

        validation_records = [r for r in first_records if r["split"] == "val" and r["epoch"] == epoch]
        assert [(r["patient"], r["frequency"]) for r in validation_records] == [
            (patient, frequency) for patient in range(len(labels)) for frequency in (1, 5)
        ]
        assert sorted(r["batch_size"] for r in validation_records) == [2, 2, 3, 3, 3, 3, 3, 3]
        assert all(r["label_count"] == 1 for r in validation_records)
        for record in validation_records:
            assert_physical_elapsed(record)

    test_records = [r for r in first_records if r["split"] == "test"]
    assert len(test_records) == len(labels)
    assert sorted(r["patient"] for r in test_records) == list(range(len(labels)))
    assert {r["frequency"] for r in test_records} == {15}
    assert {r["batch_size"] for r in test_records} == {len(labels)}
    assert all(r["shape"] == (3, 1) and r["label_positions"] == [2] for r in test_records)
    for record in test_records:
        assert_physical_elapsed(record)

    patient_zero_validation = {
        record["frequency"]: record
        for record in first_records
        if record["split"] == "val" and record["epoch"] == 0 and record["patient"] == 0
    }
    assert patient_zero_validation[1]["elapsed"][:2] == pytest.approx([0.0, 1.0])
    assert patient_zero_validation[5]["elapsed"][:4] == pytest.approx([0.0, 1.0 / 12.0, 2.0 / 12.0, 3.0 / 12.0])
