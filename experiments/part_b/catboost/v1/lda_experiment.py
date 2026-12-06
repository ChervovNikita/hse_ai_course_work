"""Fit, select and evaluate CatBoost with the v1 SVD block and balanced LDA."""

import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from protocol import LABELS, linear_control, metrics, rank_tfidf_features, validation_curve
from score_stacking import paired_intervals
from sqrt_offsets import decode, summary_row, tune_joint_shifts
from svd_experiment import project


TOP_CHI2 = {"wb": 1_000, "amazon": 500}
TOP_SVD = {"wb": 1_024, "amazon": 256}
TOPIC_COUNTS = (16, 32, 64)
TREES = 500
SHIFT_TREES = 1_000
SHIFT_MODELS = ("CatBoost + SVD + LDA, без сдвигов", "CatBoost + SVD + LDA, со сдвигами")
CURVE_PERIOD = 25
SEED = 0
THREADS = min(4, len(os.sched_getaffinity(0)))


def prepare_shared(training, evaluation, platform):
    """Keep the text block sparse; fit the same SVD rank as in experiment 1."""
    ranking = rank_tfidf_features(training)
    vectorizer = ranking["vectorizer"]
    k = TOP_CHI2[platform]
    top = ranking["column_order"][:k]
    if len(top) != k:
        raise ValueError(f"{platform}: fewer than {k} available TF-IDF features")

    x_train = vectorizer.transform(training.full_text)
    svd = TruncatedSVD(n_components=max(TOP_SVD.values()), n_iter=3, random_state=SEED)
    with threadpool_limits(limits=THREADS, user_api="blas"):
        svd.fit(x_train)
        directions = np.ascontiguousarray(svd.components_[:TOP_SVD[platform]].T)
        del svd
        train_shared = x_train[:, top].tocsc(), project(x_train, directions, TOP_SVD[platform])
        del x_train
        x_eval = vectorizer.transform(evaluation.full_text)
        eval_shared = x_eval[:, top].tocsc(), project(x_eval, directions, TOP_SVD[platform])
    return train_shared, eval_shared


def prepare_counts(training, evaluation):
    counter = CountVectorizer(min_df=20, max_df=0.6, max_features=15_000, dtype=np.float32)
    return counter.fit_transform(training.full_text), counter.transform(evaluation.full_text)


def balanced_rows(y):
    by_rating = [np.flatnonzero(y == rating) for rating in LABELS]
    m = min(5_000, *(len(indices) for indices in by_rating))
    if not m:
        raise ValueError("LDA requires training reviews from all five rating classes")
    rng = np.random.default_rng(SEED)
    rows = np.concatenate([rng.choice(indices, m, replace=False) for indices in by_rating])
    rng.shuffle(rows)
    return rows


def topic_features(x_train, x_eval, rows, n_topics):
    lda = LatentDirichletAllocation(
        n_components=n_topics, learning_method="online", batch_size=1_024, max_iter=5,
        max_doc_update_iter=30, random_state=SEED, n_jobs=THREADS,
    )
    with threadpool_limits(limits=1, user_api="blas"):
        lda.fit(x_train[rows])
        train_topics = lda.transform(x_train).astype(np.float32, copy=False)
        eval_topics = lda.transform(x_eval).astype(np.float32, copy=False)
    for coordinates in (train_topics, eval_topics):
        np.testing.assert_allclose(coordinates.sum(axis=1), 1.0, atol=1e-5)
        if not np.isfinite(coordinates).all() or (coordinates < 0).any():
            raise ValueError("Invalid LDA topic proportions")
    return train_topics, eval_topics


def make_pool(shared, topics=None, *, y=None):
    words, svd = shared
    blocks = [pd.DataFrame.sparse.from_spmatrix(words), pd.DataFrame(svd, copy=False)]
    if topics is not None:
        blocks.append(pd.DataFrame(topics, copy=False))
    features = pd.concat(blocks, axis=1, ignore_index=True, copy=False)
    return Pool(features, label=y, thread_count=THREADS)


def fit_catboost(shared, y, topics=None, *, iterations=TREES, auto_class_weights="Balanced"):
    pool = make_pool(shared, topics, y=y)
    pool.quantize(random_seed=SEED)
    model = CatBoostClassifier(
        iterations=iterations, depth=6, learning_rate=0.1, loss_function="MultiClass",
        auto_class_weights=auto_class_weights, task_type="CPU", thread_count=THREADS,
        random_seed=SEED, allow_writing_files=False,
    )
    model.fit(pool, verbose=100)
    return model


def validation_search(fit, validation, platform):
    """Fit the common features once and score every candidate at the same tree budget."""
    print(f"{platform}: подготовка TF-IDF, χ² и SVD на fit", flush=True)
    assert not set(fit.product_id) & set(validation.product_id)
    fit_shared, val_shared = prepare_shared(fit, validation, platform)
    y_fit = fit.rating.to_numpy(dtype=int)
    y_val = validation.rating.to_numpy(dtype=int)
    x_fit, x_val = prepare_counts(fit, validation)
    rows = balanced_rows(y_fit)
    curves = []
    for n_topics in (0, *TOPIC_COUNTS):
        print(f"{platform}: {n_topics} LDA-тем, {TREES} деревьев", flush=True)
        fit_topics, val_topics = (
            topic_features(x_fit, x_val, rows, n_topics) if n_topics else (None, None)
        )
        model = fit_catboost(fit_shared, y_fit, fit_topics)
        curve, _ = validation_curve(
            model, make_pool(val_shared, val_topics), y_val, period=CURVE_PERIOD,
        )
        curves.append(curve.assign(platform=platform, n_topics=n_topics))
        del model, fit_topics, val_topics
    return pd.concat(curves, ignore_index=True)


def select_components(curves):
    """Select the LDA dimension separately per platform, never using test data."""
    final = curves.loc[curves.trees.eq(TREES)].copy()
    winners = (
        final[final.n_topics.isin(TOPIC_COUNTS)]
        .sort_values(["macro_f1", "mae", "n_topics"], ascending=[False, True, True])
        .drop_duplicates("platform")
        .set_index("platform")
        .loc[list(TOP_CHI2)]
    )
    return final, winners


def fit_lda_shift_scope(fit, validation, test, platform, n_topics):
    """Train once on fit; choose a decoder on validation and apply it unchanged on test."""
    if n_topics not in TOPIC_COUNTS:
        raise ValueError(f"Unexpected number of LDA topics: {n_topics}")
    fit_groups, val_groups, test_groups = (set(part.product_id) for part in (fit, validation, test))
    assert not (fit_groups & val_groups or fit_groups & test_groups or val_groups & test_groups)
    print(f"{platform}: TF-IDF + χ² + SVD + LDA({n_topics}) на fit", flush=True)

    # Transform validation and test in one batch using only fit preprocessing.
    evaluation = pd.concat((validation, test), ignore_index=True)
    fit_shared, eval_shared = prepare_shared(fit, evaluation, platform)
    fit_counts, eval_counts = prepare_counts(fit, evaluation)
    y_fit = fit.rating.to_numpy(dtype=int)
    fit_topics, eval_topics = topic_features(fit_counts, eval_counts, balanced_rows(y_fit), n_topics)
    del fit_counts, eval_counts
    print(f"{platform}: SqrtBalanced, {SHIFT_TREES} деревьев, depth=6", flush=True)
    model = fit_catboost(
        fit_shared, y_fit, fit_topics, iterations=SHIFT_TREES, auto_class_weights="SqrtBalanced",
    )
    del fit_shared, fit_topics
    np.testing.assert_array_equal(model.classes_, LABELS)
    eval_pool = make_pool(eval_shared, eval_topics)
    del eval_shared, eval_topics
    logits = model.predict(eval_pool, prediction_type="RawFormulaVal")
    val_logits, test_logits = logits[:len(validation)], logits[len(validation):]
    zero = np.zeros(len(LABELS))
    y_val = validation.rating.to_numpy(dtype=int)
    shifts = tune_joint_shifts(val_logits, y_val)
    print(f"{platform}: сдвиги 1★–5★: {shifts.tolist()}", flush=True)

    val_scores = pd.DataFrame([
        summary_row(platform, name, y_val, decode(val_logits, offset))
        for name, offset in zip(SHIFT_MODELS, (zero, shifts))
    ]).rename(columns={"test": "platform"})
    predictions = {
        name: decode(test_logits, offset) for name, offset in zip(SHIFT_MODELS, (zero, shifts))
    }
    return shifts, val_scores, predictions


def test_predictions(train, test, platform, n_topics):
    """Refit both CatBoost arms on train and reproduce Part A controls on the same test."""
    if n_topics not in TOPIC_COUNTS:
        raise ValueError(f"Unexpected number of LDA topics: {n_topics}")
    assert not set(train.product_id) & set(test.product_id)
    y_train = train.rating.to_numpy(dtype=int)
    print(f"{platform}: подготовка TF-IDF, χ² и SVD на train", flush=True)
    train_shared, test_shared = prepare_shared(train, test, platform)
    print(f"{platform}: контрольный CatBoost без LDA", flush=True)
    control = fit_catboost(train_shared, y_train)
    control_pred = control.predict(make_pool(test_shared)).ravel().astype(int)
    del control
    print(f"{platform}: CatBoost с {n_topics} LDA-темами на train", flush=True)
    x_train, x_test = prepare_counts(train, test)
    train_topics, test_topics = topic_features(x_train, x_test, balanced_rows(y_train), n_topics)
    del x_train, x_test
    model = fit_catboost(train_shared, y_train, train_topics)
    new_pred = model.predict(make_pool(test_shared, test_topics)).ravel().astype(int)
    del model, train_shared, test_shared, train_topics, test_topics

    print(f"{platform}: линейный бейзлайн и финалист Part A", flush=True)
    return {
        "CatBoost + SVD + LDA": new_pred,
        "CatBoost + SVD": control_pred,
        "Линейный бейзлайн": linear_control(
            train, test.full_text, platform, "baseline", threads=THREADS,
        ),
        "Финалист Part A (macro-F1)": linear_control(
            train, test.full_text, platform, "part_a", threads=THREADS,
        ),
    }


def summarize_test(platform, test, predictions, n_topics):
    y = test.rating.to_numpy(dtype=int)
    groups = test.product_id.to_numpy()
    new_pred = predictions["CatBoost + SVD + LDA"]
    new = metrics(y, new_pred)
    overall, comparisons = [], []
    for name, pred in predictions.items():
        scores = metrics(y, pred)
        overall.append(dict(platform=platform, model=name, n=len(y),
                            n_topics=n_topics if name == "CatBoost + SVD + LDA" else 0,
                            **{key: scores[key] for key in ("macro_f1", "mae", "accuracy")}))
        if name != "CatBoost + SVD + LDA":
            comparisons.append(dict(
                platform=platform, control=name,
                delta_f1=new["macro_f1"] - scores["macro_f1"],
                delta_mae=new["mae"] - scores["mae"],
                **paired_intervals(y, groups, pred, new_pred, repeats=1_000),
            ))

    precision, recall, f1, support = precision_recall_fscore_support(
        y, new_pred, labels=LABELS, zero_division=0,
    )
    classes = pd.DataFrame({
        "platform": platform, "rating": LABELS, "n": support,
        "precision": precision, "recall": recall, "f1": f1,
        "mae": [np.abs(y[y == label] - new_pred[y == label]).mean()
                if count else np.nan for label, count in zip(LABELS, support)],
    })
    return pd.DataFrame(overall), pd.DataFrame(comparisons), classes
