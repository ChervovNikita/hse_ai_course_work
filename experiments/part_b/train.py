"""Fit Part B recipes and return the artifacts consumed by pipeline.py."""

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from . import pipeline


@contextmanager
def notebook_helpers():
    """Keep the original notebook modules importable without changing API sys.path."""
    root = Path(__file__).with_name("catboost")
    paths = [str(root / "v1"), str(root)]
    sys.path[:0] = paths
    try:
        yield
    finally:
        del sys.path[:len(paths)]


def _vectorizer(spec, *, char=False):
    return TfidfVectorizer(
        ngram_range=tuple(spec["char" if char else "word"]), min_df=spec["min_df"],
        max_features=spec.get("char_max_features") if char else spec["max_features"],
        analyzer="char_wb" if char else "word", sublinear_tf=spec["sublinear"],
        binary=spec["binary"], dtype=np.float32,
    )


def _fit_members(spec, imbalance, matrix, y):
    factories = {"logreg": LogisticRegression, "sgd": SGDClassifier, "linsvc": LinearSVC}
    members = spec.get("members", [spec])
    counts = np.bincount(y, minlength=6)
    if np.any(counts[1:] == 0):
        raise ValueError("Every training partition must contain all five ratings")
    weights = len(y) / (5 * counts[y])
    result = []
    for member in members:
        params = {name: value for name, value in member.items() if name not in ("name", "power")}
        model = factories[member["name"]](**params)
        power = member.get("power", {"none": 0.0, "balanced": 1.0}[imbalance])
        model.fit(matrix, y, sample_weight=weights ** power)
        scale = pipeline.member_scores(model, matrix).std() if len(members) > 1 else 1.0
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid training score scale")
        result.append((model, float(scale)))
    return result


def _linear(spec, train):
    features, model = spec["features"], spec["model"]
    normalize = features["text"] == "clean"
    texts = train.full_text.map(pipeline.normalize) if normalize else train.full_text
    vectorizers = [_vectorizer(features).fit(texts)]
    if features.get("char"):
        vectorizers.append(_vectorizer(features, char=True).fit(texts))
    state = {"normalize": normalize, "vectorizers": vectorizers}
    matrix = pipeline.linear_matrix(state, train.full_text)
    state["members"] = _fit_members(model, spec["imbalance"], matrix, train.rating.to_numpy(dtype=int))
    return state, matrix


def _stack(spec, frame):
    y = frame.rating.to_numpy(dtype=int)
    scores = np.full((len(frame), 5), np.nan)
    folds = GroupKFold(n_splits=spec["fit_scores"]["n_splits"])
    for train, holdout in folds.split(frame, y, frame.product_id):
        fitted, _ = _linear(spec, frame.iloc[train])
        scores[holdout] = pipeline.linear_scores(fitted, pipeline.linear_matrix(fitted, frame.iloc[holdout].full_text))
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete OOF stacking scores")
    return _linear(spec, frame)[0], scores


def _cat(recipe, training, fit):
    with notebook_helpers():
        from lda_experiment import balanced_rows
        from protocol import (
            prepare_rare_class_features,
            rank_tfidf_features,
            select_rare_class_feature_names,
        )
        from text_stats_experiment import select_statistics

    features = recipe["features"]
    k = features["select_k"]
    platform = recipe["dataset"]
    if features.get("rare_terms"):
        words = select_rare_class_feature_names(fit, k)
        ranking = prepare_rare_class_features(training, k, words)
    else:
        ranking = rank_tfidf_features(training)
    columns = ranking["column_order"]
    if len(columns) < k:
        raise ValueError(f"{platform}: fewer than {k} available TF-IDF features")
    state = {"platform": platform, "vectorizer": ranking["vectorizer"],
             "columns": columns if features.get("rare_terms") else columns[:k]}
    if ranking.get("additional") is not None:
        state["additional"] = ranking["additional"]
    texts = training.full_text
    y = training.rating.to_numpy(dtype=int)
    if svd_spec := features.get("svd"):
        svd = TruncatedSVD(n_components=svd_spec["fit_rank"], n_iter=svd_spec["n_iter"],
                           random_state=svd_spec["random_state"])
        svd.fit(state["vectorizer"].transform(texts))
        state["svd"] = np.ascontiguousarray(svd.components_[:svd_spec["n_components"]].T)
    if lda_spec := features.get("lda"):
        counter = CountVectorizer(**{**lda_spec["count_vectorizer"], "dtype": np.float32})
        counts = counter.fit_transform(texts)
        params = {key: value for key, value in lda_spec.items()
                  if key not in {"count_vectorizer", "training_sample"}}
        state["lda"] = LatentDirichletAllocation(**params).fit(counts[balanced_rows(y)])
        state["counter"] = counter
    stacked = None
    if spec := features.get("stack"):
        state["stack"], stacked = _stack(spec, training)
    if stats := features.get("text_statistics"):
        chosen, _ = select_statistics(fit, platform)
        if list(chosen.columns) != stats["columns"]:
            raise ValueError(f"{platform}: selected statistics do not match the catalog")
        state["stats"] = stats["columns"]
    matrix = pipeline.cat_matrix(state, texts, stack_scores=stacked)
    params = {key: value for key, value in recipe["model"].items() if key not in {"name", "quantize_seed"}}
    params.setdefault("thread_count", 4)
    model = CatBoostClassifier(**params, auto_class_weights=recipe["imbalance"], allow_writing_files=False)
    if "quantize_seed" in recipe["model"]:
        pool = Pool(matrix, label=y, thread_count=params["thread_count"])
        pool.quantize(random_seed=recipe["model"]["quantize_seed"])
        model.fit(pool, verbose=False)
    else:
        model.fit(matrix, y, verbose=False)
    if not np.array_equal(model.classes_, pipeline.LABELS):
        raise ValueError("Expected five ordered CatBoost classes")
    return state, model


def _metrics(y, predicted):
    return {
        "macro_f1": float(f1_score(y, predicted, labels=pipeline.LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, predicted)),
        "mae": float(mean_absolute_error(y, predicted)),
        **{f"f1_{i}": float(value) for i, value in enumerate(
            f1_score(y, predicted, labels=pipeline.LABELS, average=None, zero_division=0), 1
        )},
    }


def fit_artifact(recipe, partitions):
    with threadpool_limits(limits=1, user_api="blas"):
        return _fit_artifact(recipe, partitions)


def _fit_artifact(recipe, partitions):
    frame = partitions[recipe["trained_on"]]
    validation = partitions["validation"]
    y_val = validation.rating.to_numpy(dtype=int)
    shifts = np.zeros(5)
    if recipe["model"]["name"] == "catboost":
        features, model = _cat(recipe, frame, partitions["fit"])
        artifact = {"kind": "catboost", "features": features, "model": model}
    else:
        features, matrix = _linear(recipe, frame)
        artifact = {"kind": "linear", "features": features}
        if recipe["decode"] == "bias":
            with notebook_helpers():
                from score_stacking import tune_offsets

            y = frame.rating.to_numpy(dtype=int)
            oof = np.full((len(frame), 5), np.nan)
            folds = GroupKFold(n_splits=recipe["decode_params"]["folds"]["n_splits"])
            for train, holdout in folds.split(frame, y, frame.product_id):
                members = _fit_members(recipe["model"], recipe["imbalance"], matrix[train], y[train])
                oof[holdout] = pipeline.linear_scores({"members": members}, matrix[holdout])
            if not np.isfinite(oof).all():
                raise ValueError("Incomplete OOF decoder scores")
            shifts = tune_offsets(oof, y)

    scores = None
    if recipe["decode"] in {"shift_5", "joint_shift"} or "validation" in recipe["evaluation_splits"]:
        if recipe["trained_on"] != "fit":
            raise ValueError("Cannot tune or evaluate a decoder on its training rows")
        scores = pipeline.raw_scores(artifact, validation.full_text)
    if recipe["decode"] == "shift_5":
        with notebook_helpers():
            from protocol import choose_five_star_shift

        _, selected = choose_five_star_shift(y_val, scores, max_f1_drop=recipe["decode_params"]["max_macro_f1_drop"])
        shifts[4] = selected["shift"]
    elif recipe["decode"] == "joint_shift":
        with notebook_helpers():
            from sqrt_offsets import tune_joint_shifts

        shifts = tune_joint_shifts(scores, y_val)

    artifact["shifts"] = shifts
    artifact["observed_metrics"] = {
        split: _metrics(partitions[split].rating, pipeline.decode(
            scores if split == "validation" else pipeline.raw_scores(artifact, partitions[split].full_text),
            shifts, recipe["decode"],
        ))
        for split in recipe["evaluation_splits"]
    }
    return artifact
