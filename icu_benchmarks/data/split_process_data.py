import copy
import hashlib
import json
import logging
import math
import os
import pickle
import shutil
from numbers import Real
from pathlib import Path
from timeit import default_timer as timer
from typing import Any, Iterable, Optional, Union

import gin
import pandas as pd
import polars as pl
from sklearn.model_selection import (
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from icu_benchmarks.constants import RunMode
from icu_benchmarks.data.preprocessor import (
    PandasClassificationPreprocessor,
    PolarsClassificationPreprocessor,
    PolarsRegressionPreprocessor,
    Preprocessor,
)

from .constants import DataSegment, DataSplit, VarType
from .mixed_frequency import MixedFrequencyData
from .target_transform import TargetTransform


@gin.configurable("preprocess")
def preprocess_data(
    data_dir: Path,
    file_names: dict[str, str] | Any = gin.REQUIRED,
    preprocessor: type[PolarsClassificationPreprocessor | PolarsRegressionPreprocessor] = PolarsClassificationPreprocessor,
    use_static: bool = True,
    vars: dict[str, str | list[str]] | Any = gin.REQUIRED,
    modality_mapping: Optional[dict[str, list[str]]] = None,
    selected_modalities: Optional[list[str]] = None,
    seed: int = 42,
    debug: bool = False,
    cv_repetitions: int = 5,
    repetition_index: int = 0,
    cv_folds: int = 5,
    train_size: Optional[float] = None,
    load_cache: bool = False,
    generate_cache: bool = False,
    fold_index: int = 0,
    pretrained_imputation_model: Optional[str] = None,
    complete_train: bool = False,
    runmode: RunMode = RunMode.classification,
    label: Optional[str] = None,
    required_var_types: Optional[list[str]] = None,
    required_segments: Optional[list[str]] = None,
    target_transform: Optional[TargetTransform] = None,
    split_reference_outcomes_path: Optional[Path | str] = None,
    split_manifest_path: Optional[Path | str] = None,
    source_split_manifest_path: Optional[Path | str] = None,
    preprocessor_instance: Optional[Preprocessor] = None,
    fit_preprocessor: bool = True,
) -> tuple[dict[str, dict[str, pl.DataFrame]], Optional[TargetTransform]]:
    """
    Perform loading, splitting, imputing and normalising of task data.

    Args:
        use_static: Whether to use static features (for DL models).
        complete_train: Whether to use all data for training/validation.
        runmode: Run mode. Can be one of the values of RunMode
        preprocessor: Define the preprocessor.
        data_dir: Path to the directory holding the data.
        file_names: Contains the parquet file names in data_dir.
        vars: Contains the names of columns in the data.
        seed: Random seed.
        debug: Load less data if true.
        cv_repetitions: Number of times to repeat cross validation.
        repetition_index: Index of the repetition to return.
        cv_folds: Number of folds to use for cross validation.
        train_size: Fixed size of train split (including validation data).
        load_cache: Use cached preprocessed data if true.
        generate_cache: Generate cached preprocessed data if true.
        fold_index: Index of the fold to return.
        pretrained_imputation_model: pretrained imputation model to use. if None, standard imputation is used.

    Returns:
        (Preprocessed split data, fitted regression target transform or None).
        A supplied target_transform is reused without fitting (evaluation/fine-tuning).
    """
    if modality_mapping is None:
        modality_mapping = {}
    if selected_modalities is None:
        selected_modalities = ["all"]
    if required_var_types is None:
        required_var_types = ["GROUP", "SEQUENCE", "LABEL"]
    if required_segments is None:
        required_segments = [
            DataSegment.static,
            DataSegment.dynamic,
            DataSegment.outcome,
        ]

    # Source-only transfer calls this function twice with the same configs;
    # keep the caller's dictionaries and the second target call untouched.
    file_names = dict(file_names)
    vars = copy.deepcopy(vars)

    check_required_keys(vars, required_var_types)
    check_required_keys(file_names, required_segments)

    if not use_static:
        file_names.pop(DataSegment.static)
        vars.pop(DataSegment.static)

    if isinstance(vars[VarType.label], list) and len(vars[VarType.label]) > 1:
        if label is not None:
            vars[VarType.label] = [label]
        else:
            logging.debug(f"Multiple labels found and no value provided. Using first label: {vars[VarType.label]}")
            vars[VarType.label] = vars[VarType.label][0]
        logging.info(f"Using label: {vars[VarType.label]}")

    if not vars[VarType.label]:
        raise ValueError("No label selected after filtering.")
    if runmode == RunMode.regression and isinstance(vars[VarType.label], list):
        vars[VarType.label] = vars[VarType.label][0]

    reference_outcomes = None
    reference_identity = None
    if split_reference_outcomes_path is not None:
        reference_path = Path(split_reference_outcomes_path).expanduser().resolve()
        reference_outcomes, reference_fingerprint = _read_split_reference(
            reference_path,
            vars,
            runmode,
            cv_repetitions=cv_repetitions,
            cv_folds=cv_folds,
            train_size=train_size,
        )
        reference_identity = {
            "path": str(reference_path),
            "sha256": reference_fingerprint,
        }
    dumped_file_names = json.dumps(file_names, sort_keys=True)
    dumped_vars = json.dumps(vars, sort_keys=True)
    dumped_reference = json.dumps(reference_identity, sort_keys=True)
    # The modality selection changes vars and the excluded variables later on, so it must be part of the cache key
    dumped_modalities = json.dumps({"mapping": modality_mapping, "selected": selected_modalities}, sort_keys=True)

    logging.info(f"Using preprocessor: {preprocessor.__name__}")

    cat_clinical_notes = modality_mapping.get("cat_clinical_notes")
    cat_med_embeddings_map = modality_mapping.get("cat_med_embeddings_map")
    if cat_clinical_notes is not None and cat_med_embeddings_map is not None:
        vars_to_exclude = cat_clinical_notes + cat_med_embeddings_map
    else:
        vars_to_exclude = None

    cache_dir = data_dir / "cache"
    cache_filename = (
        f"v2_s_{seed}_r_{repetition_index}of{cv_repetitions}_f_{fold_index}of{cv_folds}"
        f"_t_{train_size}_d_{debug}_full_{complete_train}"
    )
    if preprocessor_instance is None:
        preprocessor_instance = preprocessor(
            use_static_features=use_static,
            vars_to_exclude=vars_to_exclude,
        )
    if isinstance(preprocessor_instance, PandasClassificationPreprocessor) and fit_preprocessor:
        preprocessor_instance.set_imputation_model(pretrained_imputation_model)

    preprocessor_instance.target_transform = target_transform
    hash_input = (
        f"{preprocessor_instance.to_cache_string()}{dumped_file_names}{dumped_vars}{dumped_modalities}{runmode}"
        f"{target_transform}"
    )
    if reference_identity is not None:
        hash_input += dumped_reference
    hash_config = hashlib.md5(hash_input.encode("utf-8"))
    cache_filename += f"_{hash_config.hexdigest()}"
    cache_file = cache_dir / cache_filename
    if generate_cache:
        preprocessor_instance.save_cache = data_dir / "preproc" / (cache_filename + "_recipe")

    if reference_outcomes is not None:
        target_outcome_file = data_dir / file_names[DataSegment.outcome]
        target_ids = pl.read_parquet(target_outcome_file, columns=[vars[VarType.group]])
        _validate_reference_ids(target_ids, reference_outcomes, vars[VarType.group])

    if load_cache:
        if cache_file.exists():
            with open(cache_file, "rb") as f:
                logging.info(f"Loading cached data from {cache_file}.")
                cached = pickle.load(f)
            if split_manifest_path is not None and reference_identity is not None:
                write_split_manifest(
                    split_manifest_path,
                    cached[0],
                    vars[VarType.group],
                    seed,
                    repetition_index,
                    fold_index,
                    reference_identity,
                )
            return cached
        else:
            logging.info(f"No cached data found in {cache_file}, loading raw features.")

    # Read parquet files into dataframes and remove the parquet file from memory
    logging.info(f"Loading data from directory {data_dir.absolute()}")
    data: dict[str, pl.DataFrame] = {
        f: pl.read_parquet(data_dir / file_names[f]) for f in file_names.keys() if os.path.exists(data_dir / file_names[f])
    }

    logging.info(f"Loaded data: {list(data.keys())}")
    sanitized_data = check_sanitize_data(data, vars)

    if DataSegment.dynamic not in sanitized_data.keys():
        logging.warning("No dynamic data found, using only static data.")

    logging.debug(f"Modality mapping: {modality_mapping}")
    if len(modality_mapping) > 0:
        # Optional modality selection
        if selected_modalities not in [None, "all", ["all"]]:
            data, vars = modality_selection(sanitized_data, modality_mapping, selected_modalities, vars)
        else:
            logging.info("Selecting all modalities.")

    # Generate the splits
    logging.info("Generating splits.")
    if not complete_train:
        if source_split_manifest_path is not None:
            sanitized_data = make_manifest_split_polars(
                sanitized_data,
                vars,
                source_split_manifest_path,
                expected_repetition=repetition_index,
                expected_fold=fold_index,
            )
        else:
            sanitized_data = make_single_split_polars(
                sanitized_data,
                vars,
                cv_repetitions,
                repetition_index,
                cv_folds,
                fold_index,
                train_size=train_size,
                seed=seed,
                debug=debug,
                runmode=runmode,
                split_reference_outcomes=reference_outcomes,
            )
    else:
        # If full train is set, we use all data for training/validation
        sanitized_data = make_train_val_polars(
            sanitized_data,
            vars,
            train_size=train_size,
            seed=seed,
            debug=debug,
            runmode=runmode,
            split_reference_outcomes=reference_outcomes,
        )

    if split_manifest_path is not None and reference_identity is None:
        reference_identity = {
            "path": str((data_dir / file_names[DataSegment.outcome]).resolve()),
            "sha256": _manifest_reference_hash(
                data[DataSegment.outcome], vars
            ),
        }
    if split_manifest_path is not None and reference_identity is not None and source_split_manifest_path is None:
        write_split_manifest(
            split_manifest_path,
            sanitized_data,
            vars[VarType.group],
            seed,
            repetition_index,
            fold_index,
            reference_identity,
        )

    # Apply preprocessing
    start = timer()
    sanitized_data = (
        preprocessor_instance.apply(sanitized_data, vars)
        if fit_preprocessor
        else preprocessor_instance.apply_fitted(sanitized_data, vars)
    )
    end = timer()
    logging.info(f"Preprocessing took {end - start:.2f} seconds.")
    logging.info(f"Checking for NaNs and nulls in {data.keys()}.")
    for _dict in sanitized_data.values():
        for key, val in _dict.items():
            # Preserve missing labels for dataset masks/filtering, rather than inventing zero targets or negatives.
            if key == DataSegment.outcome:
                continue
            logging.debug(f"Data type: {key}")
            logging.debug("Is NaN:")
            sel = _dict[key].select(pl.selectors.numeric().is_nan().max())
            logging.debug(sel.select(col.name for col in sel if col.item(0)))
            logging.debug("Has nulls:")
            sel = _dict[key].select(pl.all().has_nulls())
            logging.debug(sel.select(col.name for col in sel if col.item(0)))
            _dict[key] = val.fill_null(strategy="zero")
            _dict[key] = _dict[key].fill_nan(0)
            logging.debug("Dropping columns with nulls")
            sel = _dict[key].select(pl.all().has_nulls())
            logging.debug(sel.select(col.name for col in sel if col.item(0)))

    # Generate cache
    if generate_cache:
        caching(cache_dir, cache_file, (sanitized_data, preprocessor_instance.target_transform))
    else:
        logging.info("Cache will not be saved.")

    logging.info("Finished preprocessing.")

    return sanitized_data, preprocessor_instance.target_transform


def preprocess_data_source_only(
    source_data_dir: Path,
    target_data_dir: Path,
    *,
    source_split_manifest_path: Path | str,
    target_split_manifest_path: Path | str,
    target_existing_split_manifest_path: Path | str | None = None,
    file_names: dict[str, str],
    preprocessor: type[PolarsClassificationPreprocessor],
    use_static: bool,
    vars: dict[str, str | list[str]],
    target_split_seed: int = 42,
    cv_repetitions: int = 5,
    repetition_index: int = 0,
    cv_folds: int = 5,
    fold_index: int = 0,
    train_size: Optional[float] = None,
    debug: bool = False,
    label: Optional[str] = None,
) -> tuple[dict[str, dict[str, pl.DataFrame]], Preprocessor]:
    """Fit the ordinary single-frequency recipe on source train rows only."""
    fitted = preprocessor(use_static_features=use_static)
    preprocess_data(
        source_data_dir,
        file_names=file_names,
        preprocessor=preprocessor,
        preprocessor_instance=fitted,
        fit_preprocessor=True,
        use_static=use_static,
        vars=vars,
        seed=target_split_seed,
        cv_repetitions=cv_repetitions,
        repetition_index=repetition_index,
        cv_folds=cv_folds,
        fold_index=fold_index,
        train_size=train_size,
        debug=debug,
        label=label,
        split_manifest_path=source_split_manifest_path,
        source_split_manifest_path=source_split_manifest_path,
    )
    target, _ = preprocess_data(
        target_data_dir,
        file_names=file_names,
        preprocessor=preprocessor,
        preprocessor_instance=fitted,
        fit_preprocessor=False,
        use_static=use_static,
        vars=vars,
        seed=target_split_seed,
        cv_repetitions=cv_repetitions,
        repetition_index=repetition_index,
        cv_folds=cv_folds,
        fold_index=fold_index,
        train_size=train_size,
        debug=debug,
        label=label,
        split_manifest_path=target_split_manifest_path,
        source_split_manifest_path=target_existing_split_manifest_path,
    )
    return target, fitted


def preprocess_mixed_frequency_data(
    train_frequency_dirs: Optional[dict[str, Path]] = None,
    *,
    test_frequency: Optional[str] = None,
    test_frequency_dir: Optional[Path] = None,
    file_names: dict[str, str],
    preprocessor: type[PolarsClassificationPreprocessor],
    use_static: bool,
    vars: dict[str, str | list[str]],
    modality_mapping: Optional[dict[str, list[str]]] = None,
    selected_modalities: Optional[list[str]] = None,
    seed: int = 42,
    cv_repetitions: int = 5,
    repetition_index: int = 0,
    cv_folds: int = 5,
    fold_index: int = 0,
    train_size: Optional[float] = None,
    debug: bool = False,
    label: Optional[str] = None,
    split_manifest_path: Optional[Path | str] = None,
    include_test_frequency: bool = True,
    allow_test_frequency_overlap: bool = False,
    source_split_manifest_path: Optional[Path | str] = None,
    frequency_data_dirs: Optional[dict[str, Path]] = None,
    preprocessor_instance: Optional[PolarsClassificationPreprocessor] = None,
    fit_preprocessor: bool = True,
) -> MixedFrequencyData:
    """Preprocess arbitrary training-frequency views and one held-out test view."""
    if train_frequency_dirs is None and frequency_data_dirs is not None:
        train_frequency_dirs = {"1h": frequency_data_dirs["1h"], "5min": frequency_data_dirs["5min"]}
        test_frequency = "15min"
        test_frequency_dir = frequency_data_dirs["15min"]
    elif train_frequency_dirs is not None and test_frequency is None and test_frequency_dir is None:
        # Backward-compatible positional form for old synthetic callers and saved experiments.
        if set(train_frequency_dirs) == {"1h", "5min", "15min"}:
            test_frequency = "15min"
            test_frequency_dir = train_frequency_dirs["15min"]
            train_frequency_dirs = {"1h": train_frequency_dirs["1h"], "5min": train_frequency_dirs["5min"]}
    if not train_frequency_dirs or len(train_frequency_dirs) < 2:
        raise ValueError("Mixed-frequency preprocessing requires at least two training frequency directories.")
    if test_frequency is None or test_frequency_dir is None:
        raise ValueError("Mixed-frequency preprocessing requires exactly one test frequency and directory.")
    training_frequencies = tuple(train_frequency_dirs)
    if test_frequency in training_frequencies and not allow_test_frequency_overlap:
        raise ValueError(f"Test frequency {test_frequency!r} is also configured for training.")
    test_view_frequency = test_frequency
    if test_view_frequency in training_frequencies:
        test_view_frequency = f"__test__{test_frequency}"
    all_frequencies = training_frequencies + (test_view_frequency,)
    training_paths = {Path(path).expanduser().resolve() for path in train_frequency_dirs.values()}
    test_path = Path(test_frequency_dir).expanduser().resolve()
    if test_path in training_paths and not allow_test_frequency_overlap:
        raise ValueError("Mixed-frequency paths must be distinct.")
    if len(training_paths) != len(training_frequencies):
        raise ValueError("Mixed-frequency paths must be distinct.")
    active_frequencies = all_frequencies if include_test_frequency else training_frequencies
    frequency_codes = {name: index for index, name in enumerate(active_frequencies)}
    frequency_count = len(active_frequencies)

    vars = copy.deepcopy(vars)
    file_names = dict(file_names)
    if modality_mapping is None:
        modality_mapping = {}
    if selected_modalities is None:
        selected_modalities = ["all"]
    if not use_static:
        file_names.pop(DataSegment.static, None)
        vars.pop(DataSegment.static, None)
    if isinstance(vars[VarType.label], list):
        vars[VarType.label] = label or vars[VarType.label][0]
    required_segments = [DataSegment.dynamic, DataSegment.outcome]
    if use_static:
        required_segments.append(DataSegment.static)
    check_required_keys(vars, [VarType.group, VarType.sequence, VarType.label])
    check_required_keys(file_names, required_segments)

    raw_by_frequency: dict[str, dict[str, pl.DataFrame]] = {}
    outcome_by_frequency: dict[str, pl.DataFrame] = {}
    frequency_dirs = {**train_frequency_dirs, test_view_frequency: test_frequency_dir}
    loaded_by_path: dict[Path, dict[str, pl.DataFrame]] = {}
    for frequency in active_frequencies:
        data_dir = Path(frequency_dirs[frequency]).expanduser().resolve()
        if data_dir in loaded_by_path:
            raw_by_frequency[frequency] = loaded_by_path[data_dir]
            outcome_by_frequency[frequency] = raw_by_frequency[frequency][DataSegment.outcome]
            continue
        data = {segment: pl.read_parquet(data_dir / file_names[segment]) for segment in file_names}
        _validate_mixed_outcome(data[DataSegment.outcome], vars, frequency)
        sanitized = check_sanitize_data(data, vars)
        if modality_mapping and selected_modalities not in (None, "all", ["all"]):
            sanitized, vars = modality_selection(sanitized, modality_mapping, selected_modalities, vars)
        raw_by_frequency[frequency] = sanitized
        outcome_by_frequency[frequency] = sanitized[DataSegment.outcome]
        loaded_by_path[data_dir] = sanitized

    group = vars[VarType.group]
    label_name = vars[VarType.label]
    canonical_frequency = training_frequencies[0]
    canonical_outcomes = outcome_by_frequency[canonical_frequency].sort(group).select([group, label_name]).rows()
    for frequency in active_frequencies:
        if frequency == canonical_frequency:
            continue
        observed = outcome_by_frequency[frequency].sort(group).select([group, label_name]).rows()
        if observed != canonical_outcomes:
            raise ValueError(f"Frequency {frequency!r} stay IDs or labels do not match the {canonical_frequency!r} view.")

    if source_split_manifest_path is not None:
        canonical_split = make_manifest_split_polars(
            raw_by_frequency[canonical_frequency],
            vars,
            source_split_manifest_path,
            expected_repetition=repetition_index,
            expected_fold=fold_index,
        )
        if split_manifest_path is not None:
            Path(split_manifest_path).parent.mkdir(parents=True, exist_ok=True)
            if Path(source_split_manifest_path).resolve() != Path(split_manifest_path).resolve():
                shutil.copyfile(source_split_manifest_path, split_manifest_path)
    else:
        canonical_split = make_single_split_polars(
            raw_by_frequency[canonical_frequency],
            vars,
            cv_repetitions=cv_repetitions,
            repetition_index=repetition_index,
            cv_folds=cv_folds,
            fold_index=fold_index,
            train_size=train_size,
            seed=seed,
            debug=debug,
            runmode=RunMode.classification,
        )
    split_by_frequency = {
        canonical_frequency: canonical_split,
        **{
            frequency: _apply_mixed_split(raw_by_frequency[frequency], canonical_split, vars[VarType.group], vars)
            for frequency in active_frequencies
            if frequency != canonical_frequency
        },
    }

    if split_manifest_path is not None and source_split_manifest_path is None:
        canonical_reference = outcome_by_frequency[canonical_frequency].sort(vars[VarType.group]).select(
            [vars[VarType.group], vars[VarType.label]]
        )
        reference_identity = {
            "path": str(Path(frequency_dirs[canonical_frequency]) / file_names[DataSegment.outcome]),
            "sha256": hashlib.sha256(
                json.dumps(canonical_reference.to_dict(as_series=False), sort_keys=True, default=str).encode("utf-8")
            ).hexdigest(),
        }
        write_split_manifest(
            split_manifest_path,
            canonical_split,
            vars[VarType.group],
            seed,
            repetition_index,
            fold_index,
            reference_identity,
        )

    combined = {DataSplit.train: {}, DataSplit.val: {}, DataSplit.test: {}}
    internal_vars = copy.deepcopy(vars)
    internal_group = vars[VarType.group]
    # ponytail: fitted statistics are row-weighted across frequencies; equal-
    # frequency normalization would require a separate preprocessor extension.
    for split in (DataSplit.train, DataSplit.val):
        for segment in (DataSegment.dynamic, DataSegment.outcome, DataSegment.static):
            if segment not in file_names:
                continue
            combined[split][segment] = pl.concat(
                [
                    _decorate_mixed_frame(
                        split_by_frequency[frequency][split][segment],
                        frequency,
                        internal_group,
                        frequency_codes,
                        frequency_count,
                    )
                    for frequency in training_frequencies
                ],
                how="vertical_relaxed",
            )

    if include_test_frequency:
        for segment in (DataSegment.dynamic, DataSegment.outcome, DataSegment.static):
            if segment in file_names:
                combined[DataSplit.test][segment] = _decorate_mixed_frame(
                    split_by_frequency[test_view_frequency][DataSplit.test][segment],
                    test_view_frequency,
                    internal_group,
                    frequency_codes,
                    frequency_count,
                )
    else:
        # The existing preprocessor requires a test partition. Tuning never reads
        # 15-minute data, so validation is used only as an interface placeholder.
        # ponytail: this keeps the existing preprocessor contract; a future cache
        # path can provide a dedicated non-15-minute temporary partition.
        combined[DataSplit.test] = copy.deepcopy(combined[DataSplit.val])

    internal_vars[VarType.group] = internal_group
    if preprocessor_instance is None:
        preprocessor_instance = preprocessor(use_static_features=use_static)
    processed = (
        preprocessor_instance.apply(combined, internal_vars)
        if fit_preprocessor
        else preprocessor_instance.apply_fitted(combined, internal_vars)
    )
    views: dict[str, dict[str, dict]] = {DataSplit.train: {}, DataSplit.val: {}, DataSplit.test: {}}
    for split in (DataSplit.train, DataSplit.val, DataSplit.test):
        frequencies_for_output = (
            (test_view_frequency,) if split == DataSplit.test and include_test_frequency else training_frequencies
        )
        for frequency in frequencies_for_output:
            view = {}
            for segment in (DataSegment.features, DataSegment.outcome):
                frame = processed[split][segment]
                code = frequency_codes[frequency]
                if internal_group not in frame.columns:
                    raise ValueError("Mixed preprocessing removed its temporary composite group column.")
                view[segment] = (
                    frame.filter(pl.col(internal_group).mod(frequency_count) == code)
                    .with_columns(
                        ((pl.col(internal_group) - code) / frequency_count).cast(pl.Int64).alias(internal_group)
                    )
                    .sort([internal_group, *_time_sort_key(frame, vars)])
                )
            views[split][frequency] = view

    if not include_test_frequency:
        views[DataSplit.test] = {frequency: views[DataSplit.val][frequency] for frequency in training_frequencies}
    elif include_test_frequency and test_view_frequency != test_frequency:
        views[DataSplit.test] = {test_frequency: views[DataSplit.test].pop(test_view_frequency)}
    return MixedFrequencyData(views=views, test_frequency=test_frequency)


def preprocess_mixed_frequency_data_source_only(
    source_train_frequency_dirs: dict[str, Path],
    target_train_frequency_dirs: dict[str, Path],
    *,
    target_test_frequency: str,
    target_test_frequency_dir: Path,
    source_split_manifest_path: Path | str,
    target_split_manifest_path: Path | str,
    target_existing_split_manifest_path: Path | str | None = None,
    file_names: dict[str, str],
    preprocessor: type[PolarsClassificationPreprocessor],
    use_static: bool,
    vars: dict[str, str | list[str]],
    modality_mapping: Optional[dict[str, list[str]]] = None,
    selected_modalities: Optional[list[str]] = None,
    target_split_seed: int = 42,
    cv_repetitions: int = 5,
    repetition_index: int = 0,
    cv_folds: int = 5,
    fold_index: int = 0,
    train_size: Optional[float] = None,
    debug: bool = False,
    label: Optional[str] = None,
    preprocess_function=preprocess_mixed_frequency_data,
) -> tuple[MixedFrequencyData, Preprocessor]:
    """Fit mixed preprocessing on a source fold and bake it onto target views.

    The source call deliberately uses only the two source training-frequency
    views and the saved source manifest. The target call only bakes the fitted
    recipes; its train/validation rows are never used to fit statistics.
    """
    if set(source_train_frequency_dirs) != set(target_train_frequency_dirs):
        raise ValueError("Source and target mixed-frequency assignments must use the same frequency keys.")
    source_frequency = next(iter(source_train_frequency_dirs))
    fitted = preprocessor(use_static_features=use_static)
    preprocess_function(
        source_train_frequency_dirs,
        test_frequency=source_frequency,
        test_frequency_dir=source_train_frequency_dirs[source_frequency],
        file_names=file_names,
        preprocessor=preprocessor,
        preprocessor_instance=fitted,
        fit_preprocessor=True,
        use_static=use_static,
        vars=vars,
        modality_mapping=modality_mapping,
        selected_modalities=selected_modalities,
        seed=target_split_seed,
        cv_repetitions=cv_repetitions,
        repetition_index=repetition_index,
        cv_folds=cv_folds,
        fold_index=fold_index,
        train_size=train_size,
        debug=debug,
        label=label,
        include_test_frequency=False,
        allow_test_frequency_overlap=True,
        split_manifest_path=source_split_manifest_path,
        source_split_manifest_path=source_split_manifest_path,
    )
    target = preprocess_function(
        target_train_frequency_dirs,
        test_frequency=target_test_frequency,
        test_frequency_dir=target_test_frequency_dir,
        file_names=file_names,
        preprocessor=preprocessor,
        preprocessor_instance=fitted,
        fit_preprocessor=False,
        use_static=use_static,
        vars=vars,
        modality_mapping=modality_mapping,
        selected_modalities=selected_modalities,
        seed=target_split_seed,
        cv_repetitions=cv_repetitions,
        repetition_index=repetition_index,
        cv_folds=cv_folds,
        fold_index=fold_index,
        train_size=train_size,
        debug=debug,
        label=label,
        split_manifest_path=target_split_manifest_path,
        include_test_frequency=True,
        # The paired test view may be one of the source model's two training
        # frequencies. It is still a separate test representation; the
        # fitted preprocessor is never refit on target rows.
        allow_test_frequency_overlap=True,
        source_split_manifest_path=target_existing_split_manifest_path,
    )
    return target, fitted


def fitted_preprocessor_fingerprint(preprocessor_instance: Preprocessor) -> str:
    """Return a stable identity for the fitted recipe state, without raw rows."""
    payload = {}
    for name in ("_static_recipe", "_dynamic_recipe"):
        recipe = getattr(preprocessor_instance, name, None)
        if recipe is None:
            continue
        cached = copy.deepcopy(recipe)
        cached.cache()
        payload[name] = pickle.dumps(cached, pickle.HIGHEST_PROTOCOL)
    return hashlib.sha256(pickle.dumps(payload, pickle.HIGHEST_PROTOCOL)).hexdigest()


def _validate_mixed_outcome(outcome: pl.DataFrame, vars: dict, frequency: str) -> None:
    group = vars[VarType.group]
    label = vars[VarType.label]
    if not isinstance(group, str) or not isinstance(label, str):
        raise TypeError("Mixed-frequency classification requires string GROUP and LABEL variables.")
    missing = {group, label} - set(outcome.columns)
    if missing:
        raise ValueError(f"Frequency {frequency!r} outcomes are missing columns: {sorted(missing)}")
    if outcome[group].null_count() or outcome[label].null_count():
        raise ValueError(f"Frequency {frequency!r} outcomes contain missing stay IDs or labels.")
    if outcome[group].n_unique() != outcome.height:
        raise ValueError(f"Frequency {frequency!r} outcomes contain duplicate stay IDs.")


def load_split_manifest(
    path: Path | str,
    *,
    expected_repetition: Optional[int] = None,
    expected_fold: Optional[int] = None,
) -> tuple[pl.DataFrame, str, int, int, int]:
    """Load and strictly validate one saved split manifest."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ValueError(f"Missing split manifest: {manifest_path}")
    try:
        manifest = pl.read_parquet(manifest_path)
    except Exception as error:
        raise ValueError(f"Unreadable split manifest: {manifest_path}") from error
    required = {"seed", "repetition", "fold", "split"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Split manifest is missing metadata columns: {manifest_path}")
    id_columns = [
        column
        for column in manifest.columns
        if column not in {"seed", "repetition", "fold", "split", "reference_path", "reference_sha256"}
    ]
    if len(id_columns) != 1:
        raise ValueError(f"Split manifest must contain exactly one stay-ID column: {manifest_path}")
    id_column = id_columns[0]
    metadata = {}
    for column in ("seed", "repetition", "fold"):
        values = manifest.select(column).unique().to_series().to_list()
        if len(values) != 1 or values[0] is None:
            raise ValueError(f"Split manifest has invalid {column} metadata: {manifest_path}")
        try:
            metadata[column] = int(values[0])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Split manifest has invalid {column} metadata: {manifest_path}") from error
    if expected_repetition is not None and metadata["repetition"] != expected_repetition:
        raise ValueError(f"Split manifest repetition does not match its path: {manifest_path}")
    if expected_fold is not None and metadata["fold"] != expected_fold:
        raise ValueError(f"Split manifest fold does not match its path: {manifest_path}")
    if manifest[id_column].null_count():
        raise ValueError(f"Split manifest contains missing patient IDs: {manifest_path}")
    if set(manifest["split"].unique().to_list()) != {DataSplit.train, DataSplit.val, DataSplit.test}:
        raise ValueError(f"Split manifest must contain train, val, and test assignments: {manifest_path}")
    if manifest.select(["split", id_column]).is_duplicated().any():
        raise ValueError(f"Split manifest contains duplicate patient assignments: {manifest_path}")
    partition_ids = {
        split: set(manifest.filter(pl.col("split") == split)[id_column].to_list())
        for split in (DataSplit.train, DataSplit.val, DataSplit.test)
    }
    if not (
        partition_ids[DataSplit.train].isdisjoint(partition_ids[DataSplit.val])
        and partition_ids[DataSplit.train].isdisjoint(partition_ids[DataSplit.test])
        and partition_ids[DataSplit.val].isdisjoint(partition_ids[DataSplit.test])
    ):
        raise ValueError(f"Split manifest assigns a patient to multiple partitions: {manifest_path}")
    return manifest, id_column, metadata["seed"], metadata["repetition"], metadata["fold"]


def _manifest_reference_hash(outcome: pl.DataFrame, vars: dict) -> str:
    group = vars[VarType.group]
    label = vars[VarType.label]
    canonical = json.dumps(
        outcome.select([group, label]).sort(group).to_dict(as_series=False), sort_keys=True, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_manifest_reference(manifest: pl.DataFrame, outcome: pl.DataFrame, vars: dict, path: Path | str) -> None:
    """Validate saved outcome identity, including relocated source directories."""
    if "reference_sha256" not in manifest.columns:
        return
    hashes = manifest.select("reference_sha256").unique().to_series().to_list()
    if len(hashes) != 1 or hashes[0] is None:
        raise ValueError(f"Split manifest has invalid reference identity: {path}")
    if hashes[0] != _manifest_reference_hash(outcome, vars):
        raise ValueError(f"Split manifest reference outcomes differ from the evaluation data: {path}")


def make_manifest_split_polars(
    data: dict[str, pl.DataFrame],
    vars: dict,
    manifest_path: Path | str,
    *,
    expected_repetition: Optional[int] = None,
    expected_fold: Optional[int] = None,
) -> dict[str, dict[str, pl.DataFrame]]:
    """Partition data using saved patient assignments without random splitting."""
    manifest, manifest_id, _, _, _ = load_split_manifest(
        manifest_path,
        expected_repetition=expected_repetition,
        expected_fold=expected_fold,
    )
    group = vars[VarType.group]
    if group not in data[DataSegment.outcome].columns:
        raise ValueError(f"Manifest patient-ID column {group!r} is missing from evaluation outcomes")
    _validate_mixed_outcome(data[DataSegment.outcome], vars, "manifest")
    manifest_ids = set(manifest[manifest_id].to_list())
    outcome_ids = set(data[DataSegment.outcome][group].to_list())
    if manifest_ids != outcome_ids:
        missing = sorted(manifest_ids - outcome_ids)
        extra = sorted(outcome_ids - manifest_ids)
        raise ValueError(
            "Manifest and evaluation outcomes have different patient IDs "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    validate_manifest_reference(manifest, data[DataSegment.outcome], vars, manifest_path)
    split_ids = {
        split: manifest.filter(pl.col("split") == split)
        .select(manifest_id)
        .rename({manifest_id: group})
        for split in (DataSplit.train, DataSplit.val, DataSplit.test)
    }
    return _left_join_patient_splits(data, split_ids, vars)


def _left_join_patient_splits(
    data: dict[str, pl.DataFrame],
    split_ids: dict[str, pl.DataFrame],
    vars: dict[str, Union[str, list[str]]],
) -> dict[str, dict[str, pl.DataFrame]]:
    """Apply patient assignments with the same left-join semantics as YAIB splits."""
    group = vars[VarType.group]
    result = {}
    for split, ids in split_ids.items():
        typed_ids = ids.select(group).with_columns(pl.col(group).cast(pl.Int64))
        result[split] = {}
        for segment, frame in data.items():
            if group not in frame.columns:
                raise ValueError(f"Evaluation {segment} data is missing patient-ID column {group!r}")
            result[split][segment] = (
                typed_ids.join(
                    frame.with_columns(pl.col(group).cast(pl.Int64)),
                    on=group,
                    how="left",
                )
                .sort([group, *_time_sort_key(frame, vars)], maintain_order=True)
            )
    return result


def _apply_mixed_split(
    data: dict[str, pl.DataFrame],
    canonical_split: dict[str, dict[str, pl.DataFrame]],
    group: str,
    vars: dict,
) -> dict[str, dict[str, pl.DataFrame]]:
    result = {}
    for split in (DataSplit.train, DataSplit.val, DataSplit.test):
        ids = canonical_split[split][DataSegment.outcome].select(group).unique()
        result[split] = {
            segment: ids.join(
                frame.with_columns(pl.col(group).cast(ids[group].dtype)),
                on=group,
                how="left",
            ).sort([group, *_time_sort_key(frame, vars)], maintain_order=True)
            for segment, frame in data.items()
        }
    return result


def _decorate_mixed_frame(
    frame: pl.DataFrame,
    frequency: str,
    group: str,
    frequency_codes: dict[str, int],
    frequency_count: int,
) -> pl.DataFrame:
    # ponytail: numeric stay IDs keep the existing preprocessor's group dtype;
    # string-ID support would need a separate collision-safe composite key.
    if not frame.schema[group].is_integer():
        raise TypeError("Mixed-frequency preprocessing requires an integer stay ID column.")
    code = frequency_codes[frequency]
    return frame.with_columns((pl.col(group).cast(pl.Int64) * frequency_count + code).alias(group))


def _read_split_reference(
    path: Path,
    vars: dict[str, str | list[str]],
    runmode: RunMode,
    cv_repetitions: int,
    cv_folds: int,
    train_size: Optional[float],
) -> tuple[pl.DataFrame, str]:
    """Read and validate labels used only for stratified partition assignment."""
    if runmode is not RunMode.classification:
        raise ValueError("split_reference_outcomes_path is supported only for classification runs")
    if not path.is_file():
        raise FileNotFoundError(f"Reference outcomes file does not exist: {path}")

    _id = vars.get(VarType.group)
    label = vars.get(VarType.label)
    if not isinstance(_id, str) or not isinstance(label, str):
        raise TypeError("Reference splitting requires string GROUP and LABEL variables")

    try:
        reference = pl.read_parquet(path)
    except Exception as error:
        raise ValueError(f"Could not read reference outcomes file {path}: {error}") from error

    required_class_count = cv_folds if train_size else max(cv_folds, cv_repetitions)
    _validate_reference_frame(reference, _id, label, required_class_count, str(path))

    # Hash sorted semantic content so harmless row reordering does not change cache identity.
    canonical = json.dumps(reference.select([_id, label]).sort(_id).to_dict(as_series=False), sort_keys=True, default=str)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return reference.select([_id, label]), fingerprint


def _validate_reference_frame(
    reference: pl.DataFrame,
    _id: str,
    label: str,
    required_class_count: int,
    source: str,
) -> None:
    missing = [column for column in (_id, label) if column not in reference.columns]
    if missing:
        raise ValueError(f"Reference outcomes file {source} is missing required columns: {', '.join(missing)}")
    if reference[_id].null_count():
        raise ValueError(f"Reference outcomes file {source} contains missing {_id} values")
    if reference[_id].n_unique() != reference.height:
        raise ValueError(f"Reference outcomes file {source} contains duplicate {_id} values")

    values = reference[label].to_list()
    if not values:
        raise ValueError(f"Reference outcomes file {source} contains no outcomes")
    for value in values:
        if value is None:
            raise ValueError(f"Reference outcomes file {source} contains missing {label} values")
        if isinstance(value, Real):
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"Reference outcomes file {source} contains non-finite {label} values")
            if not numeric_value.is_integer():
                raise ValueError(f"Reference outcomes file {source} contains continuous {label} values")

    if reference[label].n_unique() < 2:
        raise ValueError(f"Reference outcomes file {source} must contain at least two classes")
    minimum_class_count = reference.group_by(label).len().get_column("len").min()
    if minimum_class_count < required_class_count:
        raise ValueError(
            f"Reference labels have only {minimum_class_count} samples in their smallest class, "
            f"but {required_class_count} stratified folds are required"
        )


def _validate_reference_ids(target_outcomes: pl.DataFrame, reference: pl.DataFrame, _id: str) -> None:
    """Require exact target/reference stay membership before any split is generated."""
    if target_outcomes[_id].null_count():
        raise ValueError(f"Target outcomes contain missing {_id} values")
    target_ids = set(target_outcomes[_id].unique().to_list())
    reference_ids = set(reference[_id].to_list())
    missing = target_ids - reference_ids
    extra = reference_ids - target_ids
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing reference IDs ({len(missing)})")
        if extra:
            details.append(f"extra reference IDs ({len(extra)})")
        raise ValueError("Reference and target outcomes must contain exactly the same stay IDs: " + ", ".join(details))


def _reference_labels_for_stays(
    stays: pl.Series,
    reference: Optional[pl.DataFrame],
    _id: str,
    label: str,
) -> Optional[pl.Series]:
    if reference is None:
        return None
    if reference[_id].null_count() or reference[_id].n_unique() != reference.height:
        raise ValueError("Reference outcomes must contain unique, non-missing stay IDs")
    requested = stays.to_frame().with_row_index("_split_order")
    aligned = (
        requested.join(
            reference.with_columns(pl.col(_id).cast(stays.dtype, strict=True)),
            on=_id,
            how="left",
        )
        .sort("_split_order")
    )
    if aligned[_id].to_list() != stays.to_list():
        raise ValueError("Reference labels are not aligned to the requested stay ID sequence")
    if aligned[label].null_count():
        raise ValueError("Reference labels could not be aligned to every target stay ID")
    return aligned[label]


def write_split_manifest(
    path: Path | str,
    data: dict[str, dict[str, pl.DataFrame]],
    _id: str,
    seed: int,
    repetition: int,
    fold: int,
    reference_identity: dict[str, str],
) -> None:
    """Persist split membership beside a run, never beside the source dataset."""
    rows = []
    for split in (DataSplit.train, DataSplit.val, DataSplit.test):
        rows.append(
            data[split][DataSegment.outcome]
            .select(_id)
            .unique()
            .with_columns(split=pl.lit(split))
        )
    manifest = (
        pl.concat(rows, how="vertical")
        .with_columns(
            seed=pl.lit(seed),
            repetition=pl.lit(repetition),
            fold=pl.lit(fold),
            reference_path=pl.lit(reference_identity["path"]),
            reference_sha256=pl.lit(reference_identity["sha256"]),
        )
        .select(["seed", "repetition", "fold", "split", _id, "reference_path", "reference_sha256"])
    )
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(manifest_path)


def flatten_column_names(*args: object) -> list[str]:
    result: list[str] = []
    for arg in args:
        if isinstance(arg, str):
            result.append(arg)
        elif isinstance(arg, Iterable) and not isinstance(arg, (str, bytes)):
            result.extend([a for a in arg if isinstance(a, str)])
    return result


def check_sanitize_data(data: dict[str, pl.DataFrame], vars: dict[str, str | list[str]]) -> dict[str, pl.DataFrame]:
    """Check for duplicates in the loaded data and remove them."""
    group: Optional[Union[str, list[str]]] = vars.get(VarType.group)
    sequence: Optional[Union[str, list[str]]] = vars.get(VarType.sequence)
    keep = "last"
    if DataSegment.static in data.keys():
        old_len = len(data[DataSegment.static])
        data[DataSegment.static] = data[DataSegment.static].unique(subset=group, keep=keep, maintain_order=True)
        if old_len != len(data[DataSegment.static]):
            logging.warning(f"Removed {old_len - len(data[DataSegment.static])} duplicates from static data.")
    if DataSegment.dynamic in data.keys():
        old_len = len(data[DataSegment.dynamic])

        data[DataSegment.dynamic] = data[DataSegment.dynamic].unique(
            subset=flatten_column_names(group, sequence), keep=keep, maintain_order=True
        )
        if old_len != len(data[DataSegment.dynamic]):
            logging.warning(f"Removed {old_len - len(data[DataSegment.dynamic])} duplicates from dynamic data.")
    if DataSegment.outcome in data.keys():
        old_len = len(data[DataSegment.outcome])
        if sequence in data[DataSegment.outcome].columns:
            # We have a dynamic outcome with group and sequence
            data[DataSegment.outcome] = data[DataSegment.outcome].unique(
                subset=flatten_column_names(group, sequence),
                keep=keep,
                maintain_order=True,
            )
        else:
            data[DataSegment.outcome] = data[DataSegment.outcome].unique(subset=group, keep=keep, maintain_order=True)
        if old_len != len(data[DataSegment.outcome]):
            logging.warning(f"Removed {old_len - len(data[DataSegment.outcome])} duplicates from outcome data.")
    return data


def modality_selection(
    data: dict[str, pl.DataFrame],
    modality_mapping: dict[str, list[str]],
    selected_modalities: list[str],
    vars: dict[str, Union[str, list[str]]],
) -> tuple[dict[str, pl.DataFrame], dict[str, Union[str, list[str]]]]:
    logging.info(f"Selected modalities: {selected_modalities}")
    selected_columns = [modality_mapping[cols] for cols in selected_modalities if cols in modality_mapping.keys()]
    if not any(col in modality_mapping.keys() for col in selected_modalities):
        raise ValueError("None of the selected modalities found in modality mapping.")
    if selected_columns == []:
        logging.info("No columns selected. Using all columns.")
        return data, vars
    selected_columns = [col for cols in selected_columns for col in cols]

    group_val = vars[VarType.group]
    label_val = vars[VarType.label]
    sequence_val = vars[VarType.sequence]

    if not (isinstance(group_val, str) and isinstance(label_val, str) and isinstance(sequence_val, str)):
        raise TypeError(
            f'Expected keys "{VarType.group}", "{VarType.label}" and "{VarType.sequence}" to be of type str, '
            f"got {type(group_val)}, {type(label_val)} and {type(sequence_val)} instead."
        )

    selected_columns.extend([group_val, label_val, sequence_val])
    old_columns = []
    # Update vars dict
    for key, value in vars.items():
        if key not in [VarType.group, VarType.label, VarType.sequence]:
            old_columns.extend(value)
            vars[key] = [col for col in value if col in selected_columns]
    # -3 because of standard columns
    logging.info(f"Selected columns: {len(selected_columns) - 3}, old columns: {len(old_columns)}")
    logging.debug(f"Difference: {set(old_columns) - set(selected_columns)}")
    # Update data dict
    for key in data.keys():
        sel_col = [col for col in data[key].columns if col in selected_columns]
        data[key] = data[key].select(sel_col)
        logging.debug(f"Selected columns in {key}: {len(data[key].columns)}")
    return data, vars


def make_train_val_pandas(
    data: dict[str, pd.DataFrame],
    vars: dict[str, Union[str, list[str]]],
    train_size: Optional[float] = 0.8,
    seed: int = 42,
    debug: bool = False,
    runmode: RunMode = RunMode.classification,
    split_reference_outcomes: Optional[pl.DataFrame | pd.DataFrame] = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Randomly splits the data into training and validation sets for fitting a full model,
    specifically designed for Pandas DataFrames.

    For a more detailed documentation refer to make_train_val(...)
    """
    _id = vars[VarType.group]
    label = vars[VarType.label]
    if not (isinstance(_id, str) and isinstance(label, str)):
        raise TypeError(
            f'Expected keys "{VarType.group}" and "{VarType.label}" to be of type str, '
            f"got {type(_id)} and {type(label)} instead."
        )

    reference = None
    if split_reference_outcomes is not None:
        if runmode is not RunMode.classification:
            raise ValueError("split_reference_outcomes is supported only for classification runs")
        reference = (
            split_reference_outcomes
            if isinstance(split_reference_outcomes, pl.DataFrame)
            else pl.DataFrame(split_reference_outcomes)
        )
        _validate_reference_frame(reference, _id, label, 2, "provided reference outcomes")
        _validate_reference_ids(pl.DataFrame(data[DataSegment.outcome]), reference, _id)

    if debug:
        logging.info("Using only 1% of the data for debugging. Note that this might lead to errors for small datasets.")
        data[DataSegment.outcome] = data[DataSegment.outcome].sample(frac=0.01, random_state=seed)

    stays = data[DataSegment.outcome][_id].unique()

    if VarType.label in vars and runmode is RunMode.classification:
        if reference is None:
            labels = data[DataSegment.outcome].groupby(_id)[label].max()
        else:
            labels = (
                pd.DataFrame({_id: stays})
                .merge(reference.to_pandas(), on=_id, how="left", sort=False)[label]
            )
        train_val_splitter = StratifiedShuffleSplit(train_size=train_size, random_state=seed, n_splits=1)
        train_indices, val_indices = list(train_val_splitter.split(stays, labels))[0]
    else:
        train_val_splitter = ShuffleSplit(train_size=train_size, random_state=seed, n_splits=1)
        train_indices, val_indices = list(train_val_splitter.split(stays))[0]

    split_ids = {
        DataSplit.train: pd.DataFrame({_id: stays[train_indices]}),
        DataSplit.val: pd.DataFrame({_id: stays[val_indices]}),
    }

    data_split: dict[str, dict[str, pd.DataFrame]] = {}

    for fold in split_ids.keys():
        data_split[fold] = {}
        for data_type in data.keys():
            merged_df = data[data_type].merge(split_ids[fold], on=_id, how="right", sort=True)
            data_split[fold][data_type] = merged_df

    data_split[DataSplit.test] = copy.deepcopy(data_split[DataSplit.val])
    return data_split


def _time_sort_key(df: pl.DataFrame, vars: dict[str, Union[str, list[str]]]) -> list[str]:
    """The sequence column to sort a segment by within each stay, if the segment has one."""
    sequence = vars.get(VarType.sequence)
    return [sequence] if isinstance(sequence, str) and sequence in df.columns else []


def make_train_val_polars(
    data: dict[str, pl.DataFrame],
    vars: dict[str, Union[str, list[str]]],
    train_size: Optional[float] = 0.8,
    seed: int = 42,
    debug: bool = False,
    runmode: RunMode = RunMode.classification,
    split_reference_outcomes: Optional[pl.DataFrame | pd.DataFrame] = None,
) -> dict[str, dict[str, pl.DataFrame]]:
    """
    Randomly splits the data into training and validation sets for fitting a full model,
    specifically designed for Polars DataFrames.

    For a more detailed documentation refer to make_train_val(...)
    """
    _id = vars[VarType.group]
    label = vars[VarType.label]
    if not (isinstance(_id, str) and isinstance(label, str)):
        raise TypeError(
            f'Expected keys "{VarType.group}" and "{VarType.label}" to be of type str, '
            f"got {type(_id)} and {type(label)} instead."
        )

    reference = None
    if split_reference_outcomes is not None:
        if runmode is not RunMode.classification:
            raise ValueError("split_reference_outcomes is supported only for classification runs")
        reference = (
            split_reference_outcomes
            if isinstance(split_reference_outcomes, pl.DataFrame)
            else pl.DataFrame(split_reference_outcomes)
        )
        _validate_reference_frame(reference, _id, label, 2, "provided reference outcomes")
        _validate_reference_ids(data[DataSegment.outcome], reference, _id)

    if debug:
        logging.info("Using only 1% of the stay_id's for debugging. Note that this might lead to errors for small datasets.")
        sampled_ids = data[DataSegment.outcome][_id].unique().sample(fraction=0.01, seed=seed)
        data[DataSegment.outcome] = data[DataSegment.outcome].filter(pl.col(_id).is_in(sampled_ids))
        if DataSegment.dynamic in data:
            data[DataSegment.dynamic] = data[DataSegment.dynamic].filter(pl.col(_id).is_in(sampled_ids))
        if DataSegment.static in data:
            data[DataSegment.static] = data[DataSegment.static].filter(pl.col(_id).is_in(sampled_ids))

    # Sort the stays and their labels the same way, so the split is reproducible and the labels line up with the stays
    stays = pl.Series(name=_id, values=data[DataSegment.outcome][_id].unique()).sort()

    if VarType.label in vars and runmode is RunMode.classification:
        labels = (
            data[DataSegment.outcome].group_by(_id).max().sort(_id)[label]
            if reference is None
            else _reference_labels_for_stays(stays, reference, _id, label)
        )
        train_val_splitter = StratifiedShuffleSplit(train_size=train_size, random_state=seed, n_splits=1)
        train_indices, val_indices = list(train_val_splitter.split(stays, labels))[0]
    else:
        train_val_splitter = ShuffleSplit(train_size=train_size, random_state=seed, n_splits=1)
        train_indices, val_indices = list(train_val_splitter.split(stays))[0]

    split = {
        DataSplit.train: stays[train_indices].cast(pl.datatypes.Int64).to_frame(),
        DataSplit.val: stays[val_indices].cast(pl.datatypes.Int64).to_frame(),
    }

    data_split: dict[str, dict[str, pl.DataFrame]] = {}

    for fold in split.keys():
        data_split[fold] = {
            data_type: split[fold]
            .join(
                data[data_type].with_columns(pl.col(_id).cast(pl.datatypes.Int64)),
                on=_id,
                how="left",
            )
            # Within a stay, keep the rows in time order: the recipe steps (fills, historical features) are row-ordered
            .sort(by=[_id, *_time_sort_key(data[data_type], vars)], maintain_order=True)
            for data_type in data.keys()
        }

    data_split[DataSplit.test] = copy.deepcopy(data_split[DataSplit.val])
    return data_split


def make_train_val(
    data: dict[str, Union[pd.DataFrame, pl.DataFrame]],
    vars: dict[str, Union[str, list[str]]],
    train_size: Optional[float] = 0.8,
    seed: int = 42,
    debug: bool = False,
    runmode: RunMode = RunMode.classification,
    polars: bool = True,
    split_reference_outcomes: Optional[pl.DataFrame | pd.DataFrame] = None,
) -> dict[str, dict[str, pl.DataFrame]] | dict[str, dict[str, pd.DataFrame]]:
    """
    Randomly splits the data into training and validation sets for fitting a full model.
    Dispatches to either a Polars or Pandas backend based on the 'polars' flag.

    Args:
        data: A dictionary containing DataFrames (either Pandas or Polars),
              divided into segments like OUTCOME, STATIC, and DYNAMIC.
        vars: A dictionary containing the names of columns (variables) in the data.
        train_size: The proportion of the dataset to include in the train split.
        seed: Random seed for reproducibility.
        debug: If True, uses only a small fraction (1%) of the data for debugging.
        runmode: The type of machine learning task (e.g., classification, regression).
        polars: If True, uses the Polars backend; otherwise, uses the Pandas backend.

    Returns:
        A dictionary containing the input data divided into 'train', 'val', and 'test'
        splits. Each split is itself a dictionary of DataFrames (Pandas or Polars)
        corresponding to the original data segments.
    """
    if polars:
        polars_data = {k: v if isinstance(v, pl.DataFrame) else pl.DataFrame(v) for k, v in data.items()}
        return make_train_val_polars(
            polars_data,
            vars,
            train_size,
            seed,
            debug,
            runmode,
            split_reference_outcomes,
        )
    else:
        pandas_data = {k: v if isinstance(v, pd.DataFrame) else v.to_pandas() for k, v in data.items()}
        return make_train_val_pandas(
            pandas_data,
            vars,
            train_size,
            seed,
            debug,
            runmode,
            split_reference_outcomes,
        )


# Use these helper functions in both make_train_val and make_single_split
def make_single_split_pandas(
    data: dict[str, pd.DataFrame],
    vars: dict[str, Union[str, list[str]]],
    cv_repetitions: int,
    repetition_index: int,
    cv_folds: int,
    fold_index: int,
    train_size: Optional[float] = None,
    seed: int = 42,
    debug: bool = False,
    runmode: RunMode = RunMode.classification,
    split_reference_outcomes: Optional[pl.DataFrame | pd.DataFrame] = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Randomly splits the data into training, validation, and test sets,
    specifically designed for Pandas DataFrames.

    For a more detailed documentation refer to make_single_splits(...)
    """
    _id = vars[VarType.group]
    label = vars[VarType.label]

    if not (isinstance(_id, str) and isinstance(label, str)):
        raise TypeError(
            f'Expected keys "{VarType.group}" and "{VarType.label}" to be of type str, '
            f"got {type(_id)} and {type(label)} instead."
        )

    reference = None
    if split_reference_outcomes is not None:
        if runmode is not RunMode.classification:
            raise ValueError("split_reference_outcomes is supported only for classification runs")
        reference = (
            split_reference_outcomes
            if isinstance(split_reference_outcomes, pl.DataFrame)
            else pl.DataFrame(split_reference_outcomes)
        )
        _validate_reference_frame(
            reference,
            _id,
            label,
            max(cv_folds, cv_repetitions if not train_size else 2),
            "provided reference outcomes",
        )
        _validate_reference_ids(pl.DataFrame(data[DataSegment.outcome]), reference, _id)

    if debug:
        logging.info("Using only 1% of the data for debugging. Note that this might lead to errors for small datasets.")
        data[DataSegment.outcome] = data[DataSegment.outcome].sample(frac=0.01, random_state=seed)

    stays = data[DataSegment.outcome][_id].unique()

    if VarType.label in vars and runmode is RunMode.classification:
        if reference is None:
            labels = data[DataSegment.outcome].groupby(_id)[label].max().reset_index(drop=True)
        else:
            labels = (
                pd.DataFrame({_id: stays})
                .merge(reference.to_pandas(), on=_id, how="left", sort=False)[label]
            )
        if labels.value_counts().min() < cv_folds:
            raise Exception(
                f"The smallest amount of samples in a class is: {labels.value_counts().min()}, "
                f"but {cv_folds} folds are requested. Reduce the number of folds or use more data."
            )

        if train_size:
            outer_cv = StratifiedShuffleSplit(cv_repetitions, train_size=train_size, random_state=seed)
        else:
            outer_cv = StratifiedKFold(cv_repetitions, shuffle=True, random_state=seed)
        inner_cv = StratifiedKFold(cv_folds, shuffle=True, random_state=seed)

        dev_indices, test_indices = list(outer_cv.split(stays, labels))[repetition_index]
        dev_stays = stays[dev_indices]
        train_indices, val_indices = list(inner_cv.split(dev_stays, labels[dev_indices]))[fold_index]
    else:
        if train_size:
            outer_cv = ShuffleSplit(cv_repetitions, train_size=train_size, random_state=seed)
        else:
            outer_cv = KFold(cv_repetitions, shuffle=True, random_state=seed)
        inner_cv = KFold(cv_folds, shuffle=True, random_state=seed)

        dev_indices, test_indices = list(outer_cv.split(stays))[repetition_index]
        dev_stays = stays[dev_indices]
        train_indices, val_indices = list(inner_cv.split(dev_stays))[fold_index]

    split_ids = {
        DataSplit.train: pd.DataFrame({_id: dev_stays[train_indices]}),
        DataSplit.val: pd.DataFrame({_id: dev_stays[val_indices]}),
        DataSplit.test: pd.DataFrame({_id: stays[test_indices]}),
    }

    data_split: dict[str, dict[str, pd.DataFrame]] = {}

    for fold in split_ids.keys():
        data_split[fold] = {}
        for data_type in data.keys():
            merged_df = data[data_type].merge(split_ids[fold], on=_id, how="right", sort=True)
            data_split[fold][data_type] = merged_df

    logging.debug(f"Data split: {data_split}")
    return data_split


def make_single_split_polars(
    data: dict[str, pl.DataFrame],
    vars: dict[str, Union[str, list[str]]],
    cv_repetitions: int,
    repetition_index: int,
    cv_folds: int,
    fold_index: int,
    train_size: Optional[float] = None,
    seed: int = 42,
    debug: bool = False,
    runmode: RunMode = RunMode.classification,
    split_reference_outcomes: Optional[pl.DataFrame | pd.DataFrame] = None,
) -> dict[str, dict[str, pl.DataFrame]]:
    """
    Randomly splits the data into training, validation, and test set,
    specifically designed for Polars DataFrames.

    For a more detailed documentation refer to make_single_splits(...)
    """
    # ID variable
    _id = vars[VarType.group]
    label = vars.get(VarType.label)
    reference = None
    if split_reference_outcomes is not None:
        if runmode is not RunMode.classification:
            raise ValueError("split_reference_outcomes is supported only for classification runs")
        reference = (
            split_reference_outcomes
            if isinstance(split_reference_outcomes, pl.DataFrame)
            else pl.DataFrame(split_reference_outcomes)
        )
        if not isinstance(label, str):
            raise TypeError("Reference splitting requires a single string LABEL variable")
        _validate_reference_frame(
            reference,
            _id,
            label,
            max(cv_folds, cv_repetitions if not train_size else 2),
            "provided reference outcomes",
        )
        _validate_reference_ids(data[DataSegment.outcome], reference, _id)
    if debug:
        logging.info("Using only 1% of the stay_id's for debugging. Note that this might lead to errors for small datasets.")
        sampled_ids = data[DataSegment.outcome][_id].unique().sample(fraction=0.01, seed=seed)
        data[DataSegment.outcome] = data[DataSegment.outcome].filter(pl.col(_id).is_in(sampled_ids))
        if DataSegment.dynamic in data:
            data[DataSegment.dynamic] = data[DataSegment.dynamic].filter(pl.col(_id).is_in(sampled_ids))
        if DataSegment.static in data:
            data[DataSegment.static] = data[DataSegment.static].filter(pl.col(_id).is_in(sampled_ids))

    # Get stay IDs from outcome segment
    stays = pl.Series(name=_id, values=data[DataSegment.outcome][_id].unique()).sort()
    # If there are labels, and the task is classification, use stratified k-fold
    if VarType.label in vars and runmode is RunMode.classification:
        # Get labels from outcome data (takes the highest value (or True) in case seq2seq classification)
        labels: pl.Series = (
            data[DataSegment.outcome].group_by(_id).max().sort(_id)[vars[VarType.label]]
            if reference is None
            else _reference_labels_for_stays(stays, reference, _id, label)
        )
        if labels.value_counts().min().item(0, 1) < cv_folds:
            raise Exception(
                f"The smallest amount of samples in a class is: {labels.value_counts().min()}, "
                f"but {cv_folds} folds are requested. Reduce the number of folds or use more data."
            )

        if train_size:
            outer_cv = StratifiedShuffleSplit(cv_repetitions, train_size=train_size, random_state=seed)
        else:
            outer_cv = StratifiedKFold(cv_repetitions, shuffle=True, random_state=seed)

        inner_cv = StratifiedKFold(cv_folds, shuffle=True, random_state=seed)
        dev, test = list(outer_cv.split(stays, labels))[repetition_index]
        dev_stays = stays[dev]
        train, val = list(inner_cv.split(dev_stays, labels[dev]))[fold_index]

    else:
        # If there are no labels, or the task is regression, use regular k-fold.
        if train_size:
            outer_cv = ShuffleSplit(cv_repetitions, train_size=train_size, random_state=seed)
        else:
            outer_cv = KFold(cv_repetitions, shuffle=True, random_state=seed)
        inner_cv = KFold(cv_folds, shuffle=True, random_state=seed)
        dev, test = list(outer_cv.split(stays))[repetition_index]
        dev_stays = stays[dev]
        train, val = list(inner_cv.split(dev_stays))[fold_index]

    split = {
        DataSplit.train: dev_stays[train].cast(pl.datatypes.Int64).to_frame(),
        DataSplit.val: dev_stays[val].cast(pl.datatypes.Int64).to_frame(),
        DataSplit.test: stays[test].cast(pl.datatypes.Int64).to_frame(),
    }

    data_split = _left_join_patient_splits(data, split, vars)
    logging.debug(f"Data split: {data_split}")
    return data_split


def make_single_split(
    data: dict[str, Union[pd.DataFrame, pl.DataFrame]],
    vars: dict[str, Union[str, list[str]]],
    cv_repetitions: int,
    repetition_index: int,
    cv_folds: int,
    fold_index: int,
    train_size: Optional[float] = None,
    seed: int = 42,
    debug: bool = False,
    runmode: RunMode = RunMode.classification,
    polars: bool = True,
    split_reference_outcomes: Optional[pl.DataFrame | pd.DataFrame] = None,
) -> dict[str, dict[str, pl.DataFrame]] | dict[str, dict[str, pd.DataFrame]]:
    """
    Randomly splits the data into training, validation, and test sets.
    Dispatches to either a Polars or Pandas backend based on the 'polars' flag.

    Args:
        data: A dictionary containing DataFrames (either Pandas or Polars),
              divided into segments like OUTCOME, STATIC, and DYNAMIC.
        vars: Contains the names of columns in the data.
        cv_repetitions: Number of times to repeat cross validation.
        repetition_index: Index of the repetition to return.
        cv_folds: Number of folds for cross validation.
        fold_index: Index of the fold to return.
        train_size: Fixed size of train split (including validation data).
        seed: Random seed.
        debug: Load less data if true.
        runmode: Run mode. Can be one of the values of RunMode
        polars: If True, uses the Polars backend; otherwise, uses the Pandas backend.

    Returns:
        Input data divided into 'train', 'val', and 'test'.
    """
    if polars:
        polars_data = {k: v if isinstance(v, pl.DataFrame) else pl.DataFrame(v) for k, v in data.items()}
        return make_single_split_polars(
            polars_data,
            vars,
            cv_repetitions,
            repetition_index,
            cv_folds,
            fold_index,
            train_size,
            seed,
            debug,
            runmode,
            split_reference_outcomes,
        )
    else:
        pandas_data = {k: v if isinstance(v, pd.DataFrame) else v.to_pandas() for k, v in data.items()}
        return make_single_split_pandas(
            pandas_data,
            vars,
            cv_repetitions,
            repetition_index,
            cv_folds,
            fold_index,
            train_size,
            seed,
            debug,
            runmode,
            split_reference_outcomes,
        )


def caching(cache_dir, cache_file, data):
    cache_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as f:
        pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
    logging.info(f"Cached data and target transform in {cache_file}.")


def check_required_keys(vars, required_keys):
    """
    Checks if all required keys are present in the vars dictionary.

    Args:
        vars (dict): The dictionary to check.
        required_keys (list): The list of required keys.

    Raises:
        KeyError: If any required key is missing.
    """
    missing_keys = [key for key in required_keys if key not in vars]
    if missing_keys:
        raise KeyError(f"Missing required keys in vars: {', '.join(missing_keys)}")
