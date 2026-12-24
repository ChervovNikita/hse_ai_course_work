"""Fit and evaluate CatBoost on chi-square TF-IDF plus truncated SVD."""

import json
import os
from io import StringIO
from pathlib import Path
from tempfile import TemporaryFile

import nbformat
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits

from protocol import (
    SCOPES,
    choose_five_star_shift,
    class_summary,
    frame_for,
    predict_with_five_star_shift,
    rank_tfidf_features,
    test_summary,
    validation_curve,
)


TOP_CHI2 = {"wb": 1_000, "amazon": 5_000, "both": 5_000}
SVD_COUNTS = (256, 512, 1_024)
TREES = 1_000
THREADS = 4
SEED = 0
PROJECTION_BATCH = 4_096


def run_directory():
    path = os.environ.get("SVD_RUN_DIR")
    if path:
        directory = Path(path).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    return None


def project(matrix, directions, count):
    """Keep only the dense SVD block; the word features stay sparse."""
    shape = (matrix.shape[0], count)
    directory = run_directory()
    if directory is None:
        coords = np.empty(shape, dtype=np.float32, order="F")
    else:
        with TemporaryFile(dir=directory) as stream:
            coords = np.memmap(stream, dtype=np.float32, mode="w+", shape=shape, order="F")
    for left in range(0, matrix.shape[0], PROJECTION_BATCH):
        right = left + PROJECTION_BATCH
        coords[left:right] = matrix[left:right] @ directions
    if isinstance(coords, np.memmap):
        coords.flush()
    return coords


def prepare_features(training, evaluation, scope, count):
    ranking = rank_tfidf_features(training)
    tfidf = ranking["vectorizer"]
    top = ranking["column_order"][:TOP_CHI2[scope]]
    x_train = tfidf.transform(training.full_text)
    # Keep the decomposition rank fixed so a prefix is defined the same way
    # during selection and during refitting on all of train.
    svd = TruncatedSVD(n_components=max(SVD_COUNTS), n_iter=3, random_state=SEED)
    with threadpool_limits(limits=THREADS, user_api="blas"):
        svd.fit(x_train)
    directions = np.ascontiguousarray(svd.components_[:count].T)
    del svd
    train_features = (x_train[:, top].tocsc(), project(x_train, directions, count))
    del x_train
    x_eval = tfidf.transform(evaluation.full_text)
    eval_features = (x_eval[:, top].tocsc(), project(x_eval, directions, count))
    return train_features, eval_features


def make_pool(features, count, labels=None):
    words, coords = features
    sparse = pd.DataFrame.sparse.from_spmatrix(words)
    dense = pd.DataFrame(coords[:, :count], copy=False)
    frame = pd.concat([sparse, dense], axis=1, ignore_index=True, copy=False)
    return Pool(frame, label=labels, thread_count=THREADS)


def fit_model(features, labels, count, checkpoint=None):
    pool = make_pool(features, count, labels)
    pool.quantize(random_seed=SEED)
    params = {}
    if checkpoint is not None:
        checkpoint.mkdir(parents=True, exist_ok=True)
        params = dict(train_dir=str(checkpoint), save_snapshot=True,
                      snapshot_file=str(checkpoint / "training.cbsnapshot"), snapshot_interval=120)
    model = CatBoostClassifier(
        iterations=TREES, loss_function="MultiClass", auto_class_weights="Balanced",
        task_type="CPU", thread_count=THREADS, allow_writing_files=checkpoint is not None, **params,
    )
    model.fit(pool, verbose=100)
    return model


def evaluate_candidate(features, training, validation, scope, count, checkpoint=None):
    fit_features, val_features = features
    y_val = validation.rating.to_numpy(dtype=int)
    print(f"{scope}: {TOP_CHI2[scope]} χ² + {count} SVD", flush=True)
    model = fit_model(fit_features, training.rating.to_numpy(dtype=int), count, checkpoint)
    val_pool = make_pool(val_features, count)
    curve, _ = validation_curve(model, val_pool, y_val)
    logits = model.predict(val_pool, prediction_type="RawFormulaVal")
    plain, shifted = choose_five_star_shift(y_val, logits, max_f1_drop=0.005)
    result = {
        "scope": scope, "n_svd": count, "n_chi2": TOP_CHI2[scope],
        "macro_f1": curve.iloc[-1].macro_f1, "mae": curve.iloc[-1].mae,
        "shift_5": shifted["shift"], "macro_f1_shift": shifted["macro_f1"],
        "mae_shift": shifted["mae"],
    }
    np.testing.assert_allclose([result["macro_f1"], result["mae"]], [plain["macro_f1"], plain["mae"]])
    return result, curve


def validation_results(data, scope):
    directory = run_directory()
    fit = frame_for(data, scope, "fit")
    val = frame_for(data, scope, "validation")
    features = None
    rows, curves = [], {}
    for count in SVD_COUNTS:
        checkpoint = directory / f"validation-{scope}-{count}" if directory else None
        artifact = checkpoint / "metrics.json" if checkpoint else None
        if artifact and artifact.is_file():
            saved = json.loads(artifact.read_text())
            row, curves[count] = saved["summary"], pd.DataFrame(saved["curve"])
            print(f"{scope}: {count} SVD — загружены сохранённые метрики", flush=True)
        else:
            if features is None:
                print(f"{scope}: подготовка TF-IDF, χ² и SVD на полном fit", flush=True)
                features = prepare_features(fit, val, scope, max(SVD_COUNTS))
            row, curves[count] = evaluate_candidate(features, fit, val, scope, count, checkpoint)
            if artifact:
                tmp = artifact.with_suffix(".tmp")
                tmp.write_text(json.dumps({"summary": row, "curve": curves[count].to_dict("records")}))
                tmp.replace(artifact)
                print(f"Сохранено: {artifact.name} ({scope}, {count} SVD)", flush=True)
        rows.append(row)
    return pd.DataFrame(rows), curves


def choose_counts(results):
    return (results.sort_values(["macro_f1", "mae", "n_svd"], ascending=[False, True, True])
            .drop_duplicates("scope").set_index("scope").loc[list(SCOPES)])


def final_predictions(data, scope, selected):
    training = frame_for(data, scope, "train")
    test = frame_for(data, scope, "test")
    count = int(selected["n_svd"])
    shift = float(selected["shift_5"])
    directory = run_directory()
    checkpoint = directory / f"test-{scope}-{count}-{shift.hex()}" if directory else None
    artifact = checkpoint / "predictions.npy" if checkpoint else None
    if artifact and artifact.is_file():
        return np.load(artifact, allow_pickle=False)
    print(f"{scope}: full train, {TOP_CHI2[scope]} χ² + {count} SVD", flush=True)
    fit_features, test_features = prepare_features(training, test, scope, count)
    model = fit_model(fit_features, training.rating.to_numpy(dtype=int), count, checkpoint)
    del fit_features
    test_pool = make_pool(test_features, count)
    logits = model.predict(test_pool, prediction_type="RawFormulaVal")
    pred = predict_with_five_star_shift(logits, shift)
    if artifact:
        tmp = artifact.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.save(stream, pred, allow_pickle=False)
        tmp.replace(artifact)
    return pred


def saved_table(path, cell_id, **kwargs):
    notebook = nbformat.read(path, as_version=4)
    cell = next(cell for cell in notebook.cells if cell.id == cell_id)
    text = next(out.data["text/plain"] for out in cell.outputs if "text/html" in out.get("data", {}))
    return pd.read_csv(StringIO(text), sep=r"\s+", **kwargs)


def saved_controls(path):
    saved = saved_table(path, "overall-test-results", index_col=0)
    controls = []
    for scope in SCOPES:
        rows = saved.loc[saved["test"].eq(scope)].set_index("model")
        part = rows.loc[[f"best_a_{scope}", "baseline_a"]].reset_index()
        part["model"] = ["Финалист Part A", "Бейзлайн"]
        controls.append(part)
    return pd.concat(controls, ignore_index=True)


def final_tables(data, catboost_predictions):
    n_wb = len(data["wb"]["test"])
    truth = frame_for(data, "both", "test").rating.to_numpy(dtype=int)
    slices = {"wb": slice(0, n_wb), "amazon": slice(n_wb, None), "both": slice(None)}
    controls = saved_controls(Path(__file__).with_name("experiments_0.ipynb"))

    # The per-scope CatBoost models were evaluated only on their own tests.
    predictions = {
        f"catboost_{scope}": np.full(len(truth), -1, dtype=int) for scope in SCOPES
    }
    for scope in SCOPES:
        predictions[f"catboost_{scope}"][slices[scope]] = catboost_predictions[scope]
    classes = class_summary(truth, predictions, slices).drop(columns="model")

    rows = []
    for scope in SCOPES:
        part = slices[scope]
        models = {"CatBoost: SVD + χ²": catboost_predictions[scope]}
        result = test_summary(truth[part], models, {scope: slice(None)})
        refs = controls.loc[controls["test"].eq(scope), result.columns.tolist()]
        assert refs["n"].eq(len(truth[part])).all()
        rows.extend([result, refs])
    return pd.concat(rows, ignore_index=True), classes
