import json
import math
import sqlite3
from pathlib import Path

import nbformat
import pandas as pd
import pytest
from nbclient import NotebookClient


NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "visualize_mortality_horizon_frequency.ipynb"


@pytest.fixture
def notebook_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("YAIB_MORTALITY_LOGS_ROOT", str(tmp_path))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {}
    cells = {cell.get("id"): cell for cell in notebook.cells}
    exec("".join(cells["configuration"].source), namespace)
    exec("".join(cells["validation"].source), namespace)
    return namespace, tmp_path


def make_run(root, key, run_name="run", tuning="untuned", folds=25, aggregate="valid", n_calls=30, trial_count=None):
    hospital, horizon, frequency, model = key
    run = root / f"{hospital}_w24_{horizon}_{frequency}" / "Mortality24" / model / run_name
    scores = {"AUC": [], "PR": []}
    for repetition in range(5):
        for fold in range(5):
            index = repetition * 5 + fold
            if index >= folds:
                continue
            values = {"AUC": 0.6 + repetition * 0.01 + fold * 0.001, "PR": 0.2 + repetition * 0.01 + fold * 0.001}
            scores["AUC"].append(values["AUC"])
            scores["PR"].append(values["PR"])
            path = run / f"repetition_{repetition}" / f"fold_{fold}"
            path.mkdir(parents=True, exist_ok=True)
            (path / "test_metrics.json").write_text(json.dumps(values))
    run.mkdir(parents=True, exist_ok=True)
    config = f"tune_hyperparameters.n_calls = {n_calls}\n" if n_calls is not None else ""
    (run / "train_config.gin").write_text(config)
    if scores and aggregate == "valid":
        means = {metric: sum(values) / len(values) for metric, values in scores.items()}
        ses = {
            metric: math.sqrt(sum((value - means[metric]) ** 2 for value in values) / len(values)) / math.sqrt(len(values))
            for metric, values in scores.items()
        }
        (run / "accumulated_test_metrics.json").write_text(json.dumps({"avg": means, "std": ses}))
    elif aggregate == "malformed":
        (run / "accumulated_test_metrics.json").write_text("{")
    if tuning in {"tuned", "untuned", "partial"}:
        trial_count = trial_count or {"tuned": 30, "untuned": 1, "partial": 2}[tuning]
        connection = sqlite3.connect(run / "hyperparameter_tuning_logs.db")
        connection.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, state TEXT)")
        connection.execute("CREATE TABLE trial_params (trial_id INTEGER, param_name TEXT)")
        connection.execute("CREATE TABLE trial_values (trial_id INTEGER, value REAL)")
        for trial_id in range(trial_count):
            value = 0.0 if tuning == "untuned" else float(trial_id + 1)
            connection.execute("INSERT INTO trials VALUES (?, 'COMPLETE')", (trial_id,))
            connection.execute("INSERT INTO trial_params VALUES (?, 'learning_rate')", (trial_id,))
            connection.execute("INSERT INTO trial_values VALUES (?, ?)", (trial_id, value))
        connection.commit()
        connection.close()
    return run


def write_manifests(run, partitions=None, missing=(), seed=7, sha="abc", overrides=None, shuffle=False):
    partitions = partitions or {"train": (1, 2), "val": (3,), "test": (4,)}
    overrides = overrides or {}
    for repetition in range(5):
        for fold in range(5):
            if (repetition, fold) in missing:
                continue
            options = overrides.get((repetition, fold), {})
            rows = []
            for split, stay_ids in options.get("partitions", partitions).items():
                rows.extend(
                    {
                        "seed": options.get("seed", seed),
                        "repetition": options.get("repetition", repetition),
                        "fold": options.get("fold", fold),
                        "split": split,
                        "stay_id": stay_id,
                        "reference_path": "/reference.parquet",
                        "reference_sha256": options.get("sha", sha),
                    }
                    for stay_id in stay_ids
                )
            if shuffle:
                rows.reverse()
            path = run / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(path)


def write_metadata(run, source, status="completed", **extra):
    payload = {
        "schema_version": 1,
        "tuning_requested": source == "current_run_tuning",
        "hyperparameter_source": source,
        "tuning_status": status,
        "tuning_budget": 30,
        "completed_trials": 30 if source == "current_run_tuning" and status == "completed" else 0,
        "trial_count": 30 if source == "current_run_tuning" and status == "completed" else 0,
        "selected_hyperparameters": {},
        "checkpoint_source": None,
    }
    payload.update(extra)
    (run / "tuning_metadata.json").write_text(json.dumps(payload))


def test_tuning_status_requires_provenance_and_complete_trials(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    assert namespace["tuning_status"](make_run(root, key, tuning="untuned")) == "Untuned"
    assert namespace["tuning_status"](make_run(root, key, run_name="tuned", tuning="tuned")) == "Tuned"
    assert namespace["tuning_status"](make_run(root, key, run_name="partial", tuning="partial")) == "Unknown"


def test_tuning_status_uses_repository_budget_when_run_config_omits_it(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    run = make_run(root, key, tuning="tuned", n_calls=None)
    info = namespace["tuning_info"](run)
    assert info["status"] == "Tuned"
    assert any("repository tuning configuration" in warning for warning in info["warnings"])
    different = make_run(root, key, run_name="different_budget", tuning="tuned", n_calls=12, trial_count=12)
    assert namespace["tuning_status"](different) == "Tuned"


def test_tuning_status_is_conservative_for_incomplete_or_bad_studies(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "15min", "LSTM")
    for state in ("FAIL", "PRUNED", "RUNNING", "WAITING"):
        run = make_run(root, key, run_name=state.lower(), tuning="tuned")
        connection = sqlite3.connect(run / "hyperparameter_tuning_logs.db")
        connection.execute("INSERT INTO trials VALUES (100, ?)", (state,))
        connection.commit()
        connection.close()
        assert namespace["tuning_status"](run) == "Unknown"
    empty = make_run(root, key, run_name="empty", tuning=None)
    connection = sqlite3.connect(empty / "hyperparameter_tuning_logs.db")
    connection.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, state TEXT)")
    connection.execute("CREATE TABLE trial_params (trial_id INTEGER, param_name TEXT)")
    connection.execute("CREATE TABLE trial_values (trial_id INTEGER, value REAL)")
    connection.commit()
    connection.close()
    assert namespace["tuning_status"](empty) == "Unknown"
    malformed = make_run(root, key, run_name="malformed_db", tuning=None)
    (malformed / "hyperparameter_tuning_logs.db").write_text("not a sqlite database")
    assert namespace["tuning_status"](malformed) == "Unknown"


def test_tuning_status_handles_resumed_and_checkpoint_configurations(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h48", "5min", "GRUD")
    resumed = make_run(root, key, tuning="tuned", n_calls=None)
    assert namespace["tuning_status"](resumed) == "Tuned"
    checkpoint = make_run(root, key, run_name="checkpoint", tuning="tuned")
    (checkpoint / "train_config.gin").write_text(
        "tune_hyperparameters.n_calls = 30\ntune_hyperparameters.checkpoint = \\\"previous/hyperparameter_tuning_logs.db\\\"\n"
    )
    assert namespace["tuning_status"](checkpoint) == "Tuned"


def test_explicit_metadata_takes_precedence_and_preserves_provenance_labels(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h48", "1h", "LSTM")
    current = make_run(root, key, tuning="untuned")
    write_metadata(current, "current_run_tuning")
    assert namespace["tuning_status"](current) == "Tuned"
    reused = make_run(root, key, run_name="reused", tuning="tuned")
    write_metadata(reused, "reused_tuned")
    assert namespace["tuning_status"](reused) == "Reused tuned"
    incomplete = make_run(root, key, run_name="incomplete_tuning", tuning="tuned")
    write_metadata(incomplete, "current_run_tuning", status="incomplete")
    assert namespace["tuning_status"](incomplete) == "Incomplete tuning"
    conflicting = make_run(root, key, run_name="conflicting", tuning="tuned")
    write_metadata(conflicting, "random_sampling")
    assert namespace["tuning_status"](conflicting) == "Untuned"
    malformed = make_run(root, key, run_name="malformed_metadata", tuning="tuned")
    (malformed / "tuning_metadata.json").write_text("{")
    assert namespace["tuning_status"](malformed) == "Tuned"


def test_selection_prefers_current_tuning_and_allows_explicit_unknown_override(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("miiv", "h12", "1h", "LSTM")
    current = make_run(root, key, run_name="current", tuning="untuned")
    write_metadata(current, "current_run_tuning")
    reused = make_run(root, key, run_name="reused", tuning="tuned")
    write_metadata(reused, "reused_tuned")
    selected = namespace["choose_run"](key)
    assert selected["selected"] is True
    assert selected["tuning"] == "Tuned"
    unknown_key = ("miiv", "h48", "1h", "LSTM")
    unknown = make_run(root, unknown_key, tuning=None)
    write_metadata(unknown, "unknown", status="unknown")
    namespace["RUN_OVERRIDES"] = {unknown_key: unknown}
    selected = namespace["choose_run"](unknown_key)
    assert selected["selected"] is True
    assert selected["tuning"] == "Unknown"


def test_config_root_is_found_from_notebooks_directory(notebook_namespace, monkeypatch):
    namespace, _ = notebook_namespace
    monkeypatch.delenv("YAIB_CONFIG_ROOT", raising=False)
    monkeypatch.chdir(NOTEBOOK.parent)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    config_cell = next(cell for cell in notebook.cells if cell.get("id") == "configuration")
    isolated = {}
    exec("".join(config_cell.source), isolated)
    assert isolated["CONFIG_ROOT"] == NOTEBOOK.parents[1] / "configs"


def test_selection_filters_untuned_and_requires_overrides(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    untuned = make_run(root, key, tuning="untuned")
    namespace["INCLUDE_UNTUNED"] = False
    item = namespace["choose_run"](key)
    assert item["status"] == "Complete"
    assert item["selected"] is False
    make_run(root, key, run_name="incomplete", tuning=None, folds=24)
    first = make_run(root, key, run_name="tuned_a", tuning="tuned")
    make_run(root, key, run_name="tuned_b", tuning="tuned")
    item = namespace["choose_run"](key)
    assert item["status"] == "Ambiguous selection"
    assert len(item["candidates"]) == 4
    namespace["RUN_OVERRIDES"] = {key: first}
    item = namespace["choose_run"](key)
    assert item["selected"] is True
    assert item["run_dir"] == first
    assert untuned.exists()


def test_metric_validation_reports_sd_and_rejects_bad_aggregates(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    run = make_run(root, key, tuning="untuned")
    item = namespace["inspect_run"](run)
    assert item["status"] == "Complete"
    assert item["sd_AUC"] > item["yaib_se_AUC"]
    assert math.isclose(item["calculated_se_AUC"], item["yaib_se_AUC"])
    (run / "accumulated_test_metrics.json").write_text(json.dumps({"avg": {"AUC": 0.99, "PR": 0.2}, "std": {"AUC": 0.1, "PR": 0.1}}))
    assert namespace["inspect_run"](run)["status"] == "Invalid"
    bad_fold = run / "repetition_0" / "fold_0" / "test_metrics.json"
    bad_fold.write_text(json.dumps({"AUC": 2, "PR": 0.2}))
    assert namespace["inspect_run"](run)["status"] == "Invalid"
    malformed = make_run(root, key, run_name="malformed", tuning=None, aggregate="malformed")
    assert namespace["inspect_run"](malformed)["status"] == "Invalid"


def test_manifest_validation_handles_missing_and_mismatched_files(notebook_namespace):
    pytest.importorskip("pyarrow")
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    run = make_run(root, key, tuning="untuned")
    write_manifests(run)
    assert namespace["manifest_info"](run)["status"] == "Available"
    (run / "repetition_0" / "fold_0" / "split_manifest.parquet").unlink()
    assert any("missing split manifest" in warning for warning in namespace["manifest_info"](run)["warnings"])
    write_manifests(run, overrides={(0, 1): {"sha": "different"}})
    assert namespace["manifest_info"](run)["status"] == "Invalid"


@pytest.mark.parametrize(
    "partitions, expected_warning",
    [
        ({"train": (1, 2, 3), "val": (4, 5), "test": (3, 6)}, "reuses a stay ID"),
        ({"train": (1, 1), "val": (2,), "test": (3,)}, "duplicate"),
        ({"train": (1, 2), "test": (3,)}, "exactly train/val/test"),
        ({"train": (1, 2), "val": (None,), "test": (3,)}, "missing stay IDs"),
    ],
)
def test_manifest_partition_integrity(notebook_namespace, partitions, expected_warning):
    pytest.importorskip("pyarrow")
    namespace, root = notebook_namespace
    run = make_run(root, ("hirid", "h12", "1h", "LSTM"), tuning="untuned")
    write_manifests(run, partitions=partitions)
    info = namespace["manifest_info"](run)
    assert info["status"] == "Invalid"
    assert any(expected_warning in warning for warning in info["warnings"])


def test_manifest_unavailable_and_metadata_consistency(notebook_namespace):
    pytest.importorskip("pyarrow")
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    run = make_run(root, key, tuning="untuned")
    assert namespace["manifest_info"](run)["status"] == "Unavailable"
    for override, warning in [({"seed": 8}, "seeds disagree"), ({"sha": "different"}, "SHA256 disagree"),
                              ({"repetition": 9}, "identifiers are inconsistent")]:
        write_manifests(run, overrides={(0, 0): override})
        info = namespace["manifest_info"](run)
        assert info["status"] == "Invalid"
        assert any(warning in text for text in info["warnings"])


@pytest.mark.parametrize("partition", ["train", "val", "test"])
def test_cross_horizon_manifest_alignment_is_partition_aware(notebook_namespace, partition):
    pytest.importorskip("pyarrow")
    namespace, root = notebook_namespace
    base = {"train": (1, 2), "val": (3,), "test": (4,)}
    h12_key = ("hirid", "h12", "1h", "LSTM")
    h48_key = ("hirid", "h48", "1h", "LSTM")
    h12 = make_run(root, h12_key, tuning="untuned")
    h48 = make_run(root, h48_key, tuning="untuned")
    write_manifests(h12, partitions=base, shuffle=True)
    write_manifests(h48, partitions=base)
    selected = {h12_key: namespace["choose_run"](h12_key), h48_key: namespace["choose_run"](h48_key)}
    selected.update({key: {"selected": False} for key in namespace["keys"] if key not in selected})
    namespace["validate_horizon_alignment"](selected)
    assert not any("disagrees" in warning for warning in selected[h12_key]["warnings"])
    changed = dict(base)
    changed[partition] = tuple(changed[partition]) + (9,)
    write_manifests(h48, partitions=changed)
    h12_item = namespace["choose_run"](h12_key)
    h48_item = namespace["choose_run"](h48_key)
    selected[h12_key], selected[h48_key] = h12_item, h48_item
    namespace["validate_horizon_alignment"](selected)
    assert selected[h12_key]["status"] == "Invalid"
    assert any(f"{partition} split disagrees at repetition_0/fold_0" in warning for warning in selected[h12_key]["warnings"])


def test_cross_horizon_provenance_unavailable_or_partial_is_reported(notebook_namespace):
    pytest.importorskip("pyarrow")
    namespace, root = notebook_namespace
    h12_key = ("hirid", "h12", "15min", "LSTM")
    h48_key = ("hirid", "h48", "15min", "LSTM")
    h12 = make_run(root, h12_key, tuning="untuned")
    h48 = make_run(root, h48_key, tuning="untuned")
    selected = {h12_key: namespace["choose_run"](h12_key), h48_key: namespace["choose_run"](h48_key)}
    selected.update({key: {"selected": False} for key in namespace["keys"] if key not in selected})
    namespace["validate_horizon_alignment"](selected)
    assert all("cross-horizon split comparison unavailable" in warning for item in (selected[h12_key], selected[h48_key]) for warning in item["warnings"] if "cross-horizon" in warning)
    write_manifests(h12)
    write_manifests(h48, missing={(0, 0)})
    assert namespace["inspect_run"](h48)["status"] == "Invalid"
    assert any("missing split manifest" in warning for warning in namespace["inspect_run"](h48)["warnings"])


def test_entire_notebook_executes_with_empty_and_mixed_synthetic_logs(tmp_path, monkeypatch):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    monkeypatch.setenv("YAIB_MORTALITY_LOGS_ROOT", str(empty_root))
    NotebookClient(notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK.parents[1])}}).execute()

    root = tmp_path / "mixed"
    complete_key = ("hirid", "h12", "1h", "LSTM")
    make_run(root, complete_key, tuning="tuned")
    make_run(root, ("hirid", "h12", "15min", "LSTM"), tuning=None, aggregate="malformed")
    ambiguous_key = ("hirid", "h12", "5min", "LSTM")
    make_run(root, ambiguous_key, run_name="tuned_a", tuning="tuned")
    make_run(root, ambiguous_key, run_name="tuned_b", tuning="tuned")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    monkeypatch.setenv("YAIB_MORTALITY_LOGS_ROOT", str(root))
    NotebookClient(notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(NOTEBOOK.parents[1])}}).execute()
    output_text = "\n".join(
        str(output.get("text", "")) + str(output.get("data", {}))
        for cell in notebook.cells
        for output in cell.get("outputs", [])
    )
    assert "0.6220" in output_text
    assert "Invalid" in output_text
    assert "Ambiguous selection" in output_text
    assert "—" in output_text
    assert not any(output.get("data", {}).get("image/png") for cell in notebook.cells for output in cell.get("outputs", []))
