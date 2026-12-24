"""Training curves and test evaluation for the first CatBoost experiment."""

import hashlib
import json
import os
import runpy
from contextlib import chdir
from itertools import chain
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from scipy.stats import chi2 as chi2_distribution
from sklearn.feature_selection import chi2
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from experiment_0 import PLATFORMS, RATINGS, ROOT, SIZES, metrics
from score_stacking import base_spec, fit_score_block, fit_vectorizers, normalize_part_a, tune_offsets, vectorizer

SCOPES = (*PLATFORMS, "both")
CLASS_WEIGHTS = "None"
FEATURE_COUNTS = (100, 1_000, 5_000)
LINEAR_THREADS = min(4, len(os.sched_getaffinity(0)))
LABELS = np.asarray(RATINGS)
PART_A = ROOT / "experiments" / "part_a"
WEIGHT_POWER = {"none": 0.0, "sqrt": 0.5, "balanced": 1.0}


def load_data():
    prepare = runpy.run_path(str(ROOT / "ml" / "prepare_splits.py"))
    data = {}
    for platform in PLATFORMS:
        with chdir(ROOT):
            reviews = prepare[f"load_{platform}"]()
        train, test = prepare["split"](reviews)
        fit, val = prepare["split"](train)
        assert tuple(map(len, (fit, val, train, test))) == SIZES[platform]
        assert not set(fit.product_id) & set(val.product_id)
        assert not set(train.product_id) & set(test.product_id)
        data[platform] = {
            name: frame[["full_text", "rating", "product_id"]]
            for name, frame in zip(("fit", "validation", "train", "test"), (fit, val, train, test))
        }
    return data


def frame_for(data, scope, split):
    if scope == "both":
        return pd.concat([data[p][split] for p in PLATFORMS], ignore_index=True)
    return data[scope][split]


def rank_tfidf_features(training):
    configs, _ = base_spec("wb", "baseline")  # Same word TF-IDF settings for every scenario.
    tfidf = vectorizer(**configs[0])
    presence = tfidf.fit_transform(training.full_text).tocsr()
    presence.eliminate_zeros()
    presence.data.fill(1)
    scores, _ = chi2(presence, training.rating.to_numpy())
    if not np.isfinite(scores).all():
        raise ValueError("Не для всех признаков удалось посчитать χ².")
    order = np.argsort(-scores, kind="stable")
    return {"vectorizer": tfidf, "column_order": order,
            "features": tfidf.get_feature_names_out()[order], "chi2": scores[order]}


def find_rare_class_features(fit, ranking, k, alpha=0.05):
    """Rank Bonferroni-significant 2★/3★/4★ features not in the fit top-k."""
    ratings = (2, 3, 4)
    tfidf = ranking["vectorizer"]
    presence = tfidf.transform(fit.full_text).tocsr()
    presence.eliminate_zeros()
    n_reviews, n_features = presence.shape
    labels = fit.rating.to_numpy()
    total_present = np.bincount(presence.indices, minlength=n_features)
    column_names = tfidf.get_feature_names_out()
    already_selected = np.zeros(n_features, dtype=bool)
    already_selected[ranking["column_order"][:k]] = True
    n_tests = len(ratings) * n_features
    candidates = {}

    for rating in ratings:
        in_class = labels == rating
        n_class = in_class.sum()
        n_rest = n_reviews - n_class
        class_present = np.bincount(presence[in_class].indices, minlength=n_features)
        rest_present = total_present - class_present
        observed = np.stack((class_present, n_class - class_present,
                             rest_present, n_rest - rest_present))
        totals = np.stack((total_present, n_reviews - total_present))
        expected = (np.array([n_class, n_rest])[:, None, None] / n_reviews * totals).reshape(4, -1)
        valid = np.flatnonzero((expected >= 5).all(axis=0))
        chi2 = (((observed[:, valid] - expected[:, valid]) ** 2) / expected[:, valid]).sum(axis=0)
        p_adjusted = np.minimum(1, chi2_distribution.sf(chi2, df=1) * n_tests)
        keep = (p_adjusted <= alpha) & ~already_selected[valid]
        columns = valid[keep]
        candidates[rating] = pd.DataFrame({
            "Признак": column_names[columns],
            "χ²": chi2[keep],
            "p-value (Бонферрони)": p_adjusted[keep],
            f"Доля у {rating}★, %": 100 * class_present[columns] / n_class,
            "Доля у остальных, %": 100 * rest_present[columns] / n_rest,
        }).sort_values(["χ²", "Признак"], ascending=[False, True], ignore_index=True)
    return candidates


def select_rare_class_feature_names(fit, k, *, ranking=None):
    """Reproduce the full ordered union from the same fit rows and top-k, without using test."""
    if ranking is None:
        ranking = rank_tfidf_features(fit)
    if not 1 <= k <= len(ranking["column_order"]):
        raise ValueError(f"Недоступное число признаков: {k}")
    candidates = find_rare_class_features(fit, ranking, k)
    return tuple(dict.fromkeys(chain.from_iterable(table["Признак"] for table in candidates.values())))


def prepare_rare_class_features(training, k, words):
    """Rebuild the usual train top-k and append the frozen fit candidates."""
    ranking = rank_tfidf_features(training)
    vocabulary = ranking["vectorizer"].vocabulary_
    base = tuple(ranking["features"][:k])
    already_present = set(base)
    extras = tuple(word for word in dict.fromkeys(words) if word not in already_present)
    extra_columns = [vocabulary[word] for word in extras if word in vocabulary]
    outside = tuple(word for word in extras if word not in vocabulary)
    additional = None
    if outside:
        config, _ = base_spec("wb", "baseline")
        # Preserve the baseline columns; terms beyond its vocabulary cap form a separate block.
        additional = vectorizer(**config[0], vocabulary={word: i for i, word in enumerate(outside)},
                                norm=None).fit(training.full_text)
    return {
        "vectorizer": ranking["vectorizer"],
        "column_order": np.r_[ranking["column_order"][:k], np.asarray(extra_columns, dtype=int)],
        "additional": additional,
        "outside": outside,
        "features": base + tuple(word for word in extras if word in vocabulary) + outside,
        "n_extra": len(extras),
    }


def transform_rare_class_features(texts, preprocessing):
    selected = preprocessing["vectorizer"].transform(texts)[:, preprocessing["column_order"]].tocsr()
    if preprocessing["additional"] is not None:
        return hstack((selected, preprocessing["additional"].transform(texts)), format="csr")
    return selected


def transform_top_features(texts, ranking, k):
    if not 1 <= k <= len(ranking["column_order"]):
        raise ValueError("k должно быть от 1 до числа доступных признаков.")
    matrix = ranking["vectorizer"].transform(texts)
    return matrix[:, ranking["column_order"][:k]].tocsr()


def prepare_validation_features(data, scope, ranking):
    fit = frame_for(data, scope, "fit")
    val = frame_for(data, scope, "validation")
    k = max(FEATURE_COUNTS)
    return (transform_top_features(fit.full_text, ranking, k), fit.rating.to_numpy(dtype=int),
            transform_top_features(val.full_text, ranking, k), val.rating.to_numpy(dtype=int))


def fit_catboost(x_train, y_train, *, auto_class_weights=CLASS_WEIGHTS, thread_count=None):
    model = CatBoostClassifier(auto_class_weights=auto_class_weights, thread_count=thread_count)
    # Keep CatBoost's default file writing out of the notebook directory.
    with TemporaryDirectory() as temp, chdir(temp):
        model.fit(x_train, y_train, verbose=False)
    return model


def validation_curve(model, x_val, y, *, period=10):
    np.testing.assert_array_equal(model.classes_, LABELS)
    history = []
    for step, predictions in enumerate(
        model.staged_predict(x_val, prediction_type="Class", eval_period=period), start=1,
    ):
        pred = predictions.ravel()
        history.append(dict(trees=min(step * period, model.tree_count_),
                            macro_f1=f1_score(y, pred, labels=LABELS, average="macro", zero_division=0),
                            mae=np.abs(pred - y).mean()))
    assert history and history[-1]["trees"] == model.tree_count_
    return pd.DataFrame(history), pred


def train_and_validate(scope, k, prepared, *, auto_class_weights=CLASS_WEIGHTS, run_dir=None):
    x_fit, y_fit, x_val, y_val = prepared
    if not 1 <= k <= x_fit.shape[1]:
        raise ValueError(f"Недоступное число признаков для {scope}: {k}")
    start = perf_counter()
    model = fit_catboost(x_fit[:, :k], y_fit, auto_class_weights=auto_class_weights)
    curve, pred = validation_curve(model, x_val[:, :k], y_val)
    row = dict(scope=scope, n_features=k, auto_class_weights=auto_class_weights, trees=model.tree_count_,
               seconds=perf_counter() - start, **metrics(y_val, pred))
    if run_dir is not None:
        pd.DataFrame([row]).to_csv(run_dir / f"validation_{scope}_{k}.csv", index=False)
        curve.to_csv(run_dir / f"curve_{scope}_{k}.csv", index=False)
    return row, curve, pred


def choose_feature_counts(validation_results):
    chosen = validation_results.sort_values(
        ["macro_f1", "mae", "n_features"], ascending=[False, True, True], kind="stable",
    ).drop_duplicates("scope").set_index("scope")
    return chosen.loc[list(SCOPES)]


def final_catboost(data, scope, k, evaluation_text, *, auto_class_weights=CLASS_WEIGHTS):
    training = frame_for(data, scope, "train")
    ranking = rank_tfidf_features(training)
    x_train = transform_top_features(training.full_text, ranking, k)
    x_eval = transform_top_features(evaluation_text, ranking, k)
    model = fit_catboost(x_train, training.rating.to_numpy(dtype=int), auto_class_weights=auto_class_weights)
    return model.predict(x_eval).ravel()


def part_a_config(platform, base):
    results = pd.read_csv(PART_A / "results_final.csv")
    if base == "baseline":
        step, label = "0_baseline", "baseline"
    elif platform == "wb":
        step, label = "4_logreg", "C=0.5"
    else:
        step, label = "7_ensemble_macro_f1", "logreg + sgd + linsvc"
    rows = results[(results.dataset == platform) & (results.step == step) & (results.label == label)]
    return json.loads(rows.loc[rows.macro_f1.idxmax(), "key"])


def saved_baseline():
    paths = (PART_A / "baseline.joblib", PART_A.parent / "part_b" / "baseline.joblib")
    path = next((path for path in paths if path.is_file()), None)
    if path is None:
        return None

    def sha256(file_path):
        with file_path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    artifact = joblib.load(path)
    manifest = artifact["manifest"]
    versions = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}
    checks = [
        manifest["versions"] == versions,
        manifest["split_code_hash"] == sha256(ROOT / "ml" / "prepare_splits.py"),
        set(artifact["models"]) == set(PLATFORMS),
    ]
    for platform in PLATFORMS:
        expected = manifest["config"][platform]
        config = {name: expected[name] for name in ("features", "model", "imbalance", "decode")}
        config["features"] = {"char": None, "binary": False, **config["features"]}
        checks.extend((
            config == part_a_config(platform, "baseline"),
            manifest["input_hashes"][platform] == sha256(ROOT / "data" / f"{platform}_reviews.csv.gz"),
        ))
    if not all(checks):
        raise ValueError(f"Saved baseline does not match Part A configuration, data, or environment: {path}")
    return artifact["models"]


def linear_control(training, evaluation_text, platform, base, *, threads=LINEAR_THREADS):
    """Reproduce the fixed Part A configuration and its test-time decoder."""
    config = part_a_config(platform, base)
    features, model = config["features"], config["model"]
    if not features["sublinear"] or features["binary"]:
        raise ValueError("Unexpected TF-IDF settings in the selected Part A configuration.")
    configs = [dict(min_df=features["min_df"], max_features=features["max_features"],
                    ngram_range=tuple(features["word"]))]
    if features["char"]:
        configs.append(dict(min_df=features["min_df"], max_features=300_000,
                            ngram_range=tuple(features["char"]), analyzer="char_wb"))
    members = [(member["name"], {k: v for k, v in member.items() if k not in ("name", "power")},
                member["power"] if "power" in member else WEIGHT_POWER[config["imbalance"]])
               for member in model.get("members", [model])]
    train_text = training.full_text
    if features["text"] == "clean":
        train_text = train_text.map(normalize_part_a)
        evaluation_text = evaluation_text.map(normalize_part_a)
    x_train, x_eval = fit_vectorizers(train_text, evaluation_text, configs)
    y_train = training.rating.to_numpy(dtype=int)
    offsets = 0
    if config["decode"] == "bias":
        # Part A keeps the TF-IDF fitted on train fixed while it refits the
        # classifiers in the three product folds used to choose the offsets.
        oof = np.full((len(y_train), len(LABELS)), np.nan)
        groups = training.product_id.to_numpy()
        for train, holdout in GroupKFold(n_splits=3).split(x_train, y_train, groups):
            oof[holdout] = fit_score_block(x_train[train], y_train[train], x_train[holdout], members, threads)
        if not np.isfinite(oof).all():
            raise ValueError(f"Incomplete Part A scores: {platform}")
        offsets = tune_offsets(oof, y_train)
    scores = fit_score_block(x_train, y_train, x_eval, members, threads)
    return LABELS[(scores + offsets).argmax(axis=1)]


def evaluate_catboost_test(data, selected_k, *, auto_class_weights=CLASS_WEIGHTS):
    if set(selected_k) != set(SCOPES):
        raise ValueError("Сначала выберите число признаков для каждой модели на валидации.")
    test = frame_for(data, "both", "test")
    n_wb = len(data["wb"]["test"])
    slices = {"wb": slice(0, n_wb), "amazon": slice(n_wb, None), "both": slice(None)}
    predictions = {}
    for scope in SCOPES:
        print(f"{scope}: обучение на полном train, {selected_k[scope]} признаков, {auto_class_weights}", flush=True)
        predictions[f"catboost_{scope}"] = final_catboost(
            data, scope, int(selected_k[scope]), test.full_text, auto_class_weights=auto_class_weights,
        )
    return test.rating.to_numpy(dtype=int), predictions, slices


def evaluate_test(data, selected_k, *, threads=LINEAR_THREADS, use_saved_baseline=True):
    y_test, predictions, slices = evaluate_catboost_test(data, selected_k)
    test = frame_for(data, "both", "test")

    for platform in PLATFORMS:
        predictions[f"best_a_{platform}"] = linear_control(
            data[platform]["train"], test.full_text, platform, "part_a", threads=threads,
        )
    predictions["best_a_both"] = np.concatenate([
        predictions[f"best_a_{platform}"][slices[platform]] for platform in PLATFORMS
    ])
    baselines = saved_baseline() if use_saved_baseline else None
    predictions["baseline_a"] = np.concatenate([
        baselines[p].predict(data[p]["test"].full_text) if baselines is not None
        else linear_control(data[p]["train"], data[p]["test"].full_text, p, "baseline", threads=threads)
        for p in PLATFORMS
    ])
    return y_test, predictions, slices


def test_summary(y, predictions, slices):
    rows = []
    for scope, part in slices.items():
        for model, pred in predictions.items():
            values = metrics(y[part], pred[part])
            rows.append(dict(test=scope, model=model, n=len(y[part]),
                             macro_f1=values["macro_f1"], mae=values["mae"]))
    return pd.DataFrame(rows)


def class_summary(y, predictions, slices):
    rows = []
    for scope, part in slices.items():
        model = f"catboost_{scope}"
        true, pred = y[part], predictions[model][part]
        f1 = f1_score(true, pred, labels=LABELS, average=None, zero_division=0)
        for rating, f1_value in zip(RATINGS, f1):
            mask = true == rating
            support = int(mask.sum())
            rows.append(dict(test=scope, model=model, rating=rating, n=support,
                             share_pct=100 * support / len(true), f1=f1_value,
                             mae=np.abs(true[mask] - pred[mask]).mean() if support else np.nan))
    return pd.DataFrame(rows)


def confusion_percentages(y_true, y_pred):
    """Share of each true class predicted as each class, in percent."""
    counts = confusion_matrix(y_true, y_pred, labels=LABELS)
    support = counts.sum(axis=1, keepdims=True)
    values = np.divide(100.0 * counts, support, out=np.full(counts.shape, np.nan), where=support != 0)
    return pd.DataFrame(values, index=[f"class {rating}" for rating in RATINGS],
                        columns=[f"процент {rating}" for rating in RATINGS])


def train_balanced_fit_artifact(data, scope, k, out):
    """Train and save the fit-only model and the inputs needed to reuse it."""
    training = frame_for(data, scope, "fit")
    ranking = rank_tfidf_features(training)
    x_train = transform_top_features(training.full_text, ranking, k)
    model = fit_catboost(x_train, training.rating.to_numpy(dtype=int), auto_class_weights="Balanced")
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{scope}_balanced_fit"
    model.save_model(str(out / f"{stem}.cbm"))
    joblib.dump({
        "vectorizer": ranking["vectorizer"],
        "column_order": ranking["column_order"][:k].copy(),
        "features": ranking["features"][:k].copy(),
        "scope": scope,
        "training_split": "fit",
        "auto_class_weights": "Balanced",
        "n_features": k,
    }, out / f"{stem}_tfidf.joblib", compress=3)


def load_balanced_fit_artifact(out, scope):
    """Load a trusted local model and its matching TF-IDF preprocessing."""
    stem = f"{scope}_balanced_fit"
    model = CatBoostClassifier()
    model.load_model(str(out / f"{stem}.cbm"))
    preprocessing = joblib.load(out / f"{stem}_tfidf.joblib")
    return model, preprocessing


def _five_star_alternative(logits):
    other = logits[:, :4].argmax(axis=1)
    gap = logits[np.arange(len(logits)), other] - logits[:, 4]
    return other + 1, gap


def predict_with_five_star_shift(logits, shift):
    """Choose the top class after increasing the 5-star logit; ties go to the lower class."""
    other, gap = _five_star_alternative(logits)
    return np.where(shift > gap, 5, other)


def five_star_shift_candidates(y, logits):
    """Score zero and each distinct positive-shift decision on the full validation set."""
    other, gap = _five_star_alternative(logits)
    plain = np.where(gap < 0, 5, other)
    size = len(LABELS)
    initial = confusion_matrix(y, plain, labels=LABELS).ravel()
    indices = np.flatnonzero(gap >= 0)
    indices = indices[np.argsort(gap[indices], kind="stable")]
    thresholds = gap[indices]
    if len(indices):
        # A switch moves one observation from its best non-5 prediction to 5.
        true_rows = (y[indices] - 1) * size
        deltas = np.zeros((len(indices), size**2), dtype=np.int32)
        order = np.arange(len(indices))
        deltas[order, true_rows + other[indices] - 1] = -1
        deltas[order, true_rows + size - 1] = 1
        ends = np.flatnonzero(np.r_[thresholds[1:] != thresholds[:-1], True])
        matrices = np.vstack([initial, initial + deltas.cumsum(axis=0)[ends]])
        shifts = np.r_[0.0, np.nextafter(thresholds[ends], np.inf)]
    else:
        matrices = initial[None, :]
        shifts = np.array([0.0])
    matrices = matrices.reshape(-1, size, size)
    denom = matrices.sum(axis=1) + matrices.sum(axis=2)
    diag = matrices.diagonal(axis1=1, axis2=2)
    f1 = np.divide(2 * diag, denom, out=np.zeros(diag.shape, dtype=float), where=denom != 0)
    distance = np.abs(LABELS[:, None] - LABELS[None, :])
    mae = (matrices * distance).sum(axis=(1, 2)) / len(y)
    return pd.DataFrame({"shift": shifts, "macro_f1": f1.mean(axis=1), "mae": mae})


def choose_five_star_shift(y, logits, *, max_f1_drop):
    candidates = five_star_shift_candidates(y, logits)
    plain = candidates.iloc[0]
    eligible = candidates[candidates.macro_f1 >= plain.macro_f1 - max_f1_drop]
    chosen = eligible.sort_values(["mae", "macro_f1", "shift"], ascending=[True, False, True]).iloc[0]
    return plain, chosen


def saved_none_results(notebook_path):
    """Reuse the completed None run when executing only the Balanced section."""
    import nbformat

    notebook = nbformat.read(notebook_path, as_version=4)
    cells = {cell.id: cell for cell in notebook.cells}

    def table(cell_id, **kwargs):
        displays = [out.data["text/plain"] for out in cells[cell_id].outputs
                    if out.output_type == "display_data" and "text/plain" in out.data]
        if len(displays) != 1:
            raise ValueError(f"Нет сохранённой таблицы из прогона None: {cell_id}")
        return pd.read_csv(StringIO(displays[0]), sep=r"\s+", **kwargs)

    winners = table("validation-winners", skiprows=[1])
    k = winners["n_features"].astype(int).to_dict()
    if set(k) != set(SCOPES) or not set(k.values()) <= set(FEATURE_COUNTS):
        raise ValueError("Сохранённый выбор числа признаков не соответствует прогону None.")
    return k, table("overall-test-results"), table("test-results-by-class")


def balanced_comparisons(balanced_test, balanced_classes, none_test, none_classes):
    """Return the two weight comparisons and the separate Part A comparison."""
    names = [f"catboost_{scope}" for scope in SCOPES]
    overall = balanced_test.merge(
        none_test[none_test.model.isin(names)], on=["test", "model", "n"], how="inner",
        suffixes=("_balanced", "_none"), validate="one_to_one",
    )
    per_class = balanced_classes.merge(
        none_classes.drop(columns="share_pct"), on=["test", "model", "rating", "n"], how="inner",
        suffixes=("_balanced", "_none"), validate="one_to_one",
    )
    controls = []
    for scope in SCOPES:
        current = balanced_test[(balanced_test.test == scope) & (balanced_test.model == f"catboost_{scope}")]
        previous = none_test[(none_test.test == scope) & none_test.model.isin(["baseline_a", f"best_a_{scope}"])]
        if len(current) != 1 or len(previous) != 2 or not previous.n.eq(current.n.iloc[0]).all():
            raise ValueError(f"Не совпадают тестовые выборки для сравнения с Part A: {scope}")
        controls.extend((current.assign(model=current.model + " (Balanced)"), previous))
    if len(overall) != len(SCOPES) ** 2 or len(per_class) != len(SCOPES) * len(RATINGS):
        raise ValueError("Не совпадают тестовые строки для сравнения Balanced и None.")
    overall = overall[["test", "model", "n", "macro_f1_none", "macro_f1_balanced", "mae_none", "mae_balanced"]]
    per_class = per_class[["test", "model", "rating", "n", "share_pct", "f1_none", "f1_balanced",
                           "mae_none", "mae_balanced"]]
    return overall, per_class, pd.concat(controls, ignore_index=True)
