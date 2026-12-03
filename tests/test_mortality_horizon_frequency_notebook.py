import json
import math
import sqlite3
from pathlib import Path

import nbformat
import pytest


NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "visualize_mortality_horizon_frequency.ipynb"


@pytest.fixture
def notebook_namespace(tmp_path, monkeypatch):
    monkeypatch.setenv("YAIB_MORTALITY_LOGS_ROOT", str(tmp_path))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {}
    exec("".join(notebook.cells[2].source), namespace)
    exec("".join(notebook.cells[4].source), namespace)
    return namespace, tmp_path


def make_run(root, key, run_name="run", tuning="untuned", folds=25, aggregate="valid"):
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
    (run / "train_config.gin").write_text("tune_hyperparameters.n_calls = 30\n")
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
        trial_count = {"tuned": 30, "untuned": 1, "partial": 2}[tuning]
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


def test_tuning_status_requires_provenance_and_complete_trials(notebook_namespace):
    namespace, root = notebook_namespace
    key = ("hirid", "h12", "1h", "LSTM")
    assert namespace["tuning_status"](make_run(root, key, tuning="untuned")) == "Untuned"
    assert namespace["tuning_status"](make_run(root, key, run_name="tuned", tuning="tuned")) == "Tuned"
    assert namespace["tuning_status"](make_run(root, key, run_name="partial", tuning="partial")) == "Unknown"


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
    rows = []
    for split, ids in (("train", (1, 2)), ("val", (3,)), ("test", (4,))):
        rows.extend({"seed": 7, "repetition": 0, "fold": 0, "split": split, "stay_id": stay_id,
                     "reference_path": "/reference.parquet", "reference_sha256": "abc"} for stay_id in ids)
    import pandas as pd

    frame = pd.DataFrame(rows)
    for repetition in range(5):
        for fold in range(5):
            current = frame.assign(repetition=repetition, fold=fold)
            path = run / f"repetition_{repetition}" / f"fold_{fold}" / "split_manifest.parquet"
            current.to_parquet(path)
    assert namespace["manifest_info"](run)["status"] == "Available"
    (run / "repetition_0" / "fold_0" / "split_manifest.parquet").unlink()
    assert any("missing split manifest" in warning for warning in namespace["manifest_info"](run)["warnings"])
    frame.assign(repetition=0, fold=1, reference_sha256="different").to_parquet(
        run / "repetition_0" / "fold_1" / "split_manifest.parquet"
    )
    assert namespace["manifest_info"](run)["status"] == "Invalid"
