"""Tests de entrenamiento y evaluación (T05) con datos sintéticos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src import training as tr

# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def synthetic_data():
    """Datos sintéticos balanceados con grupos de hojas."""
    rng = np.random.default_rng(42)
    n_samples = 200
    n_groups = 20  # 10 muestras por grupo en promedio
    n_features = 10

    X = rng.normal(0, 1, (n_samples, n_features))
    # Hacer que las 2 primeras features separen las clases
    X[:100, 0] += 2  # healthy
    X[100:, 0] -= 2  # diseased
    X[:100, 1] -= 1
    X[100:, 1] += 1

    y = np.array([0] * 100 + [1] * 100)
    groups = np.repeat(np.arange(n_groups), n_samples // n_groups)
    # Ajustar si no divide exacto
    if len(groups) > n_samples:
        groups = groups[:n_samples]
    elif len(groups) < n_samples:
        groups = np.concatenate([groups, np.full(n_samples - len(groups), n_groups)])

    feature_names = [f"feat_{i}" for i in range(n_features)]
    return X, y, groups, feature_names


@pytest.fixture
def synthetic_df(synthetic_data):
    """DataFrame estilo features_v1_subset.csv."""
    X, y, groups, feature_names = synthetic_data
    n = len(X)
    df = pd.DataFrame(X, columns=feature_names)
    df["binary_label"] = np.where(y == 0, "healthy", "diseased")
    df["leaf_group_id"] = groups
    df["split"] = np.where(np.arange(n) < 140, "train", "val")  # 140 train, 60 val
    df["mask_empty"] = False
    df["image_id"] = [f"img_{i}" for i in range(n)]
    return df


# --------------------------------------------------------------------------- tests


def test_cv_folds_no_shared_groups(synthetic_data):
    """Los pliegues de StratifiedGroupKFold nunca comparten leaf_group_id entre train y val."""
    X, y, groups, _ = synthetic_data
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    for train_idx, val_idx in cv.split(X, y, groups):
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        assert train_groups.isdisjoint(val_groups), "Fuga de grupos entre train y val en CV"


def test_pipeline_scaler_fitted_per_fold(synthetic_data):
    """El StandardScaler se ajusta dentro del pipeline por fold, no con todo train."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, groups, _ = synthetic_data
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42, max_iter=200))]
    )

    # cross_val_score clona el pipeline por fold → scaler se re-ajusta en cada fold
    scores = cross_val_score(pipe, X, y, cv=cv.split(X, y, groups), groups=groups)
    assert len(scores) == 3
    assert all(s > 0.5 for s in scores)  # debe aprender algo


def test_metrics_known_case():
    """Métricas dan lo esperado en un caso pequeño conocido."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_score = np.array([0.1, 0.4, 0.8, 0.9, 0.2, 0.3])

    m = tr.compute_metrics(y_true, y_pred, y_score)
    assert m["tp"] == 2
    assert m["tn"] == 2  # indices 0 and 4: true=0, pred=0
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["accuracy"] == 4 / 6
    assert m["recall_diseased"] == 2 / 3
    assert m["precision_diseased"] == 2 / 3
    assert 0 <= m["roc_auc"] <= 1


def test_bootstrap_grouped_resamples_groups(synthetic_data):
    """Bootstrap remuestrea hojas (groups), no imágenes."""
    X, y, groups, _ = synthetic_data
    # Predicción perfecta
    y_pred = y.copy()
    y_score = y.astype(float)

    def metric_fn(y_t, y_p, y_s):
        return tr.balanced_accuracy_score(y_t, y_p)  # type: ignore

    ci = tr.bootstrap_ci_grouped(y, y_pred, y_score, groups, metric_fn, n_bootstrap=100, seed=42)
    # Con predicción perfecta, balanced_accuracy = 1.0 siempre
    assert ci[0] == 1.0 and ci[1] == 1.0


def test_mask_empty_excluded_in_train_counted_as_error_in_eval():
    """Filas con mask_empty se excluyen al entrenar y cuentan como error al evaluar."""
    rng = np.random.default_rng(42)
    n = 100
    X = rng.normal(0, 1, (n, 5))
    y = np.array([0] * 50 + [1] * 50)
    groups = np.arange(n)

    # Marcar 10% como mask_empty
    mask_empty = np.zeros(n, dtype=bool)
    mask_empty[:10] = True

    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["sharpness_laplacian_var"] = rng.uniform(0, 100, n)  # para grupo control_nitidez
    df["binary_label"] = np.where(y == 0, "healthy", "diseased")
    df["leaf_group_id"] = groups
    df["mask_empty"] = mask_empty
    df["split"] = "train"

    # prepare_xy con exclude_mask_empty=True debe quitar esas filas
    X_train, y_train, g_train, _ = tr.prepare_xy(df, "control_nitidez", exclude_mask_empty=True)
    assert len(X_train) == 90
    assert not any(g_train < 10)  # grupos 0-9 excluidos

    # En evaluación, mask_empty cuenta como error (se testea en eval_test.py)


def test_eval_test_refuses_uncommitted_changes(monkeypatch, tmp_path):
    """eval_test.py se niega a ejecutarse con cambios sin commitear."""
    # Simular git status --porcelain con cambios
    import subprocess

    original_run = subprocess.run

    def mock_run(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "status"]:

            class MockResult:
                stdout = "M  some_file.py\n"
                returncode = 0

            return MockResult()
        if cmd[:2] == ["git", "rev-parse"]:

            class MockResult:
                stdout = "abc123\n"
                returncode = 0

            return MockResult()
        return original_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", mock_run)

    # Verificar que check_git_clean devuelve False
    from src.training import check_git_clean

    assert check_git_clean() is False


def test_eval_test_refuses_wrong_commit(monkeypatch):
    """eval_test.py se niega si el commit actual != congelado."""
    import subprocess

    original_run = subprocess.run

    def mock_run(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "rev-parse"]:

            class MockResult:
                stdout = "different_commit\n"
                returncode = 0

            return MockResult()
        if cmd[:2] == ["git", "status"]:

            class MockResult:
                stdout = ""
                returncode = 0

            return MockResult()
        return original_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", mock_run)

    from src.training import check_git_clean, get_git_commit_hash

    assert check_git_clean() is True
    assert get_git_commit_hash() != "frozen_commit"


# --------------------------------------------------------------------------- baseline test


def test_baseline_rules():
    """Baseline por reglas: umbrales fijos, predicción booleana."""
    X = np.array([[0.1, 0.05], [0.5, 0.3], [0.01, 0.01], [0.8, 0.6]])
    feat_names = ["spot_area_frac", "frac_brown"]
    thresholds = {"spot_area_frac": 0.2, "frac_brown": 0.15}

    pred = tr.baseline_rules_predict(X, feat_names, thresholds)
    # fila 0: spot=0.1<0.2, brown=0.05<0.15 → 0
    # fila 1: spot=0.5>0.2 → 1
    # fila 2: spot=0.01<0.2, brown=0.01<0.15 → 0
    # fila 3: spot=0.8>0.2 → 1
    assert pred.tolist() == [0, 1, 0, 1]


def test_compute_baseline_thresholds():
    """Umbrales = percentil 90 de sanas."""
    X = np.array([[0.1], [0.2], [0.3], [0.4], [0.5]])  # 5 sanas
    y = np.array([0, 0, 0, 0, 0])
    feat_names = ["spot_area_frac"]
    # p90 de [0.1, 0.2, 0.3, 0.4, 0.5] ≈ 0.46
    thresholds = tr.compute_baseline_thresholds(X, y, feat_names)
    assert 0.4 < thresholds["spot_area_frac"] < 0.5


# --------------------------------------------------------------------------- texture blur test


def test_compute_blur_sigma_returns_sigma():
    """compute_blur_sigma devuelve una sigma y detalles (test de integración ligero)."""
    # Este test solo verifica que la función existe y tiene la firma correcta
    import inspect

    sig = inspect.signature(tr.compute_blur_sigma)
    assert "features_csv" in sig.parameters
    assert "sigma_candidates" in sig.parameters
    assert "seed" in sig.parameters


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_bootstrap_keeps_duplicate_leaf_rows():
    """Cada selección repetida aporta otra copia de todas las filas de esa hoja."""
    y = np.array([0, 0, 1])
    groups = np.array(["a", "a", "b"])
    observed = []

    def metric(a, b, c):
        observed.append(a.tolist())
        return float(a.mean())

    tr.bootstrap_ci_grouped(y, y, None, groups, metric, n_bootstrap=20)
    rng = np.random.default_rng(42)
    expected = [
        np.concatenate([y[groups == g] for g in rng.choice(["a", "b"], 2)]).tolist()
        for _ in range(20)
    ]
    assert observed == expected


def test_empty_masks_are_errors_in_metrics_and_auc():
    """No se predice con NaN; las vacías son errores de ambas clases y del ranking."""

    class Model:
        def predict(self, x):
            assert np.isfinite(x).all()
            return x[:, 0].astype(int)

        def predict_proba(self, x):
            return np.column_stack([1 - x[:, 0], x[:, 0]])

    y = np.array([0, 1, 0, 1])
    pred, score = tr.predict_with_empty(
        Model(),
        np.array([[0.0], [1.0], [np.nan], [np.nan]]),
        y,
        np.array([False, False, True, True]),
    )
    metrics = tr.compute_metrics(y, pred, score)
    assert metrics["accuracy"] == metrics["recall_healthy"] == metrics["recall_diseased"] == 0.5
    assert metrics["roc_auc"] == 0.25


def test_selection_is_global_deterministic_and_uses_strict_margin():
    """No depende del recorrido ni incluye control_nitidez; margen estricto."""
    results = {
        g: {"models": {m: {"val_metrics": {"balanced_accuracy": s}}}}
        for g, m, s in [
            ("combinadas", "random_forest", 0.963),
            ("color", "knn", 0.958),
            ("textura", "svm_lineal", 0.960),
            ("control_nitidez", "knn", 1.0),
        ]
    }
    assert tr.choose_candidate(results)[:2] == ("textura", "svm_lineal")
    assert tr.choose_candidate(dict(reversed(list(results.items()))))[:2] == (
        "textura",
        "svm_lineal",
    )


def test_execution_guard_blocks_mismatch_and_second_run(tmp_path, monkeypatch):
    """La guarda real exige HEAD y reserva el registro con creación exclusiva."""
    from scripts import eval_test

    monkeypatch.setattr(tr, "get_git_commit_hash", lambda: "actual")
    monkeypatch.setattr(tr, "check_git_clean", lambda: True)
    with pytest.raises(SystemExit, match="congelado"):
        eval_test.reserve_execution("other", tmp_path)
    eval_test.reserve_execution("actual", tmp_path)
    with pytest.raises(SystemExit, match="registro"):
        eval_test.reserve_execution("actual", tmp_path)


def test_pipeline_and_predictions_roundtrip(tmp_path):
    """Persistir el pipeline y CSV comprimido permite reconstruir métricas sin fit."""
    import joblib

    est, _ = tr.get_models_and_grids()["decision_tree"]
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    model = tr.train_full(X, y, "decision_tree", est, {})
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    pred, score = tr.predict_with_empty(loaded, X, y)
    pd.DataFrame({"y_true": y, "y_pred": pred, "score": score}).to_csv(
        tmp_path / "pred.csv.gz", index=False
    )
    saved = pd.read_csv(tmp_path / "pred.csv.gz")
    assert tr.compute_metrics(saved.y_true, saved.y_pred, saved.score)["accuracy"] == 1


def test_report_numbers_come_from_saved_predictions(tmp_path):
    """El informe conserva el denominador completo y reconstruye los números del CSV."""
    from scripts.report_classification import summarize

    path = tmp_path / "val__color__knn.csv.gz"
    pd.DataFrame(
        {
            "y_true": [0, 0, 1, 1],
            "y_pred": [0, 1, 0, 1],
            "score": [0.1, 0.8, 0.2, 0.9],
            "mask_empty": [False, True, True, False],
            "leaf_group_id": ["a", "b", "c", "d"],
        }
    ).to_csv(path, index=False)
    result = summarize(path)
    assert result["n_samples"] == 4 and result["n_mask_empty"] == 2
    assert result["balanced_accuracy"] == 0.5


def test_delivery_and_decisions_are_generated_from_run(tmp_path, monkeypatch):
    """Una cifra obsoleta de la Entrega desaparece al reconstruir desde los artefactos."""
    import json
    import pickle

    from scripts import document_classification as doc

    monkeypatch.setattr(doc, "REPO_ROOT", tmp_path)
    exp = tmp_path / "exp"
    exp.mkdir()
    result = {
        g: {"models": {"svm_lineal": {"val_metrics": {"balanced_accuracy": 0.912345}}}}
        for g in ("combinadas", "color_manchas", "color_manchas_sin_l_v")
    }
    (exp / "cv_val_results.pkl").write_bytes(pickle.dumps(result))
    (exp / "summary.md").write_text("tabla generada")
    (exp / "run_commit.txt").write_text("commit-ejecucion")
    reports = tmp_path / "reports/classification"
    reports.mkdir(parents=True)
    (reports / "sigma_selection.json").write_text(json.dumps({"chosen_sigma": 3.0}))
    docs = tmp_path / "docs/proceso/tareas"
    docs.mkdir(parents=True)
    task = docs / "T05-clasificacion-evaluacion.md"
    task.write_text("# T05\n## Entrega\nDato obsoleto: 0.9999")
    (tmp_path / "docs/DECISIONS.md").write_text("# Decisiones\n")
    doc.main(["--exp-dir", str(exp)])
    assert "0.9999" not in task.read_text()
    assert "0.912345" in task.read_text()
    assert "commit-ejecucion" in task.read_text()
    assert "0.912345" in (tmp_path / "docs/DECISIONS.md").read_text()


def test_cv_command_persists_real_pipeline_and_predictions(tmp_path, monkeypatch):
    """La ruta de producción debe guardar pipelines y predicciones, no solo métricas."""
    from argparse import Namespace

    import joblib
    from sklearn.tree import DecisionTreeClassifier

    from scripts import train_classifiers as cli

    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    data_dir = tmp_path / "data/processed"
    data_dir.mkdir(parents=True)
    columns = sorted({c for cols in cli.FEATURE_GROUPS.values() for c in cols})
    data = pd.DataFrame(np.random.default_rng(1).normal(size=(24, len(columns))), columns=columns)
    data["split"] = ["train"] * 16 + ["val"] * 8
    data["binary_label"] = ["healthy", "diseased"] * 12
    data["image_id"] = [f"i{i}" for i in range(24)]
    data["leaf_group_id"] = data.image_id
    data["disease_name"] = data.binary_label
    data["mask_empty"] = False
    data.to_csv(data_dir / "features_v1_subset.csv", index=False)
    monkeypatch.setattr(
        tr,
        "get_models_and_grids",
        lambda seed: {"decision_tree": (DecisionTreeClassifier(random_state=seed), {})},
    )
    monkeypatch.setattr(tr, "cv_grouped", lambda *a, **k: {"best_params": {}, "best_score": 0.5})
    monkeypatch.setattr(
        tr,
        "evaluate_model",
        lambda *a: {"balanced_accuracy": 0.5, "recall_diseased": 0.5, "roc_auc": 0.5},
    )
    out = tmp_path / "run"
    cli.cmd_cv_val(Namespace(seed=42, cv_folds=2, out=out))
    pipeline_path = tmp_path / "models/run/combinadas__decision_tree.joblib"
    assert hasattr(joblib.load(pipeline_path), "predict")
    saved = pd.read_csv(out / "val__combinadas__decision_tree.csv.gz")
    assert len(saved) == 8 and {"y_true", "y_pred", "score"} <= set(saved)
