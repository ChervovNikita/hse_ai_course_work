"""Grouped out-of-fold score stacking for experiment 3."""

import argparse
import os
import re
import runpy
from contextlib import chdir
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from experiment_0 import PLATFORMS, RATINGS, ROOT, SIZES, classifier, metrics

BASES = ("baseline", "part_a")
STAGES = ("scores", "scores+svd", "scores+stats", "scores+svd+stats")
SEED = 0
FOLDS = 3
SVD_DIM = 256
TREES = 300
RATINGS_ARRAY = np.asarray(RATINGS)
TFIDF = dict(min_df=3, max_features=200_000, ngram_range=(1, 2))
META = dict(depth=4, learning_rate=0.05, l2_leaf_reg=3, auto_class_weights="Balanced")
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
WB_MARKERS = re.compile(r"(?m)^(?:Достоинства|Недостатки):[ \t]*")
EMOJI_A = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")
NEGATIONS = {
    "wb": frozenset("не ни нет нету без нельзя никогда никто ничто ничего нигде никак".split()),
    "amazon": frozenset("no not never neither nor none nobody nothing nowhere without cannot".split()),
}
STATS = {
    "wb": ("negation_count", "negation_share", "has_negation"),
    "amazon": ("negation_count", "negation_share", "has_negation", "punct_!"),
}


def review_splits(platform):
    prepare = runpy.run_path(str(ROOT / "ml" / "prepare_splits.py"))
    with chdir(ROOT):
        all_reviews = prepare[f"load_{platform}"]()
    train, test = prepare["split"](all_reviews)
    assert (len(train), len(test)) == SIZES[platform][2:]
    fit, val = prepare["split"](train)
    assert (len(fit), len(val)) == SIZES[platform][:2]
    assert not set(fit.product_id) & set(val.product_id)
    return tuple(frame[["full_text", "rating", "product_id"]].reset_index(drop=True)
                 for frame in (fit, val))


def vectorizer(**parameters):
    return TfidfVectorizer(dtype=np.float32, sublinear_tf=True, binary=False, **parameters)


def normalize_part_a(text):
    text = text.lower().replace("ё", "е")
    text = EMOJI_A.sub(lambda match: f" emoji{ord(match.group()):x} ", text)
    return re.sub(r"\d+", "0", re.sub(r"!+", " excl ", text))


def base_spec(platform, base):
    # Chosen macro-F1 rows of part_a/results_final.csv; no search in this experiment.
    if base == "baseline":
        return [TFIDF], [("logreg", {"C": 2.0}, 1.0)]
    if platform == "wb":
        return [
            dict(min_df=2, max_features=None, ngram_range=(1, 2)),
            dict(min_df=2, max_features=300_000, ngram_range=(2, 5), analyzer="char_wb"),
        ], [("logreg", {"C": 0.5}, 0.0)]
    return [dict(min_df=2, max_features=None, ngram_range=(1, 3))], [
        ("logreg", {"C": 1.0}, 0.0),
        ("sgd", {"alpha": 3e-6}, 0.5),
        ("linsvc", {"C": 0.1}, 0.5),
    ]


def fit_vectorizers(fit, val, configs):
    word_blocks, val_blocks = [], []
    for config in configs:
        vec = vectorizer(**config)
        word_blocks.append(vec.fit_transform(fit))
        val_blocks.append(vec.transform(val))
    if len(configs) == 1:
        return word_blocks[0], val_blocks[0]
    return hstack(word_blocks, format="csr"), hstack(val_blocks, format="csr")


def train_weights(y, power):
    counts = np.bincount(y, minlength=6)
    assert np.all(counts[1:] > 0), "All five ratings must occur in every train fold."
    return (len(y) / (len(RATINGS) * counts[y])) ** power


def member_scores(model, x):
    assert np.array_equal(model.classes_, RATINGS_ARRAY)
    if hasattr(model, "predict_proba"):
        return np.log(np.clip(model.predict_proba(x), 1e-12, None))
    return model.decision_function(x)


def fit_score_block(x_fit, y, x_eval, members, threads):
    factories = {
        "logreg": lambda **params: LogisticRegression(max_iter=1000, **params),
        "sgd": lambda **params: SGDClassifier(loss="log_loss", random_state=SEED, **params),
        "linsvc": LinearSVC,
    }
    scores = []
    with threadpool_limits(limits=threads, user_api="blas"):
        for name, params, power in members:
            model = factories[name](**params)
            model.fit(x_fit, y, sample_weight=train_weights(y, power))
            score = member_scores(model, x_eval)
            if len(members) > 1:
                # Part A averages the members with scales learned on their own train rows.
                scale = member_scores(model, x_fit).std()
                assert np.isfinite(scale) and scale > 0
                score = score / scale
            scores.append(score)
    return np.mean(scores, axis=0)


def score_features(fit, val, platform, base, threads):
    configs, members = base_spec(platform, base)
    fit_text, val_text = fit.full_text, val.full_text
    if platform == "amazon" and base == "part_a":
        fit_text, val_text = fit_text.map(normalize_part_a), val_text.map(normalize_part_a)
    y = fit.rating.to_numpy(dtype=int)
    groups = fit.product_id.to_numpy()
    oof = np.full((len(fit), len(RATINGS)), np.nan)
    fold_id = np.full(len(fit), -1, dtype=np.int8)
    folds = GroupKFold(n_splits=FOLDS).split(fit, y, groups)
    for number, (train, holdout) in enumerate(folds):
        assert not set(groups[train]) & set(groups[holdout])
        assert np.all(fold_id[holdout] == -1)
        started = perf_counter()
        x_train, x_holdout = fit_vectorizers(fit_text.iloc[train], fit_text.iloc[holdout], configs)
        oof[holdout] = fit_score_block(x_train, y[train], x_holdout, members, threads)
        fold_id[holdout] = number
        del x_train, x_holdout
        print(f"{platform}/{base}: OOF fold {number + 1}/{FOLDS} "
              f"({len(holdout):,} scored rows; {perf_counter() - started:.1f}s)", flush=True)

    assert np.isfinite(oof).all() and np.all(fold_id >= 0)
    x_fit, x_val = fit_vectorizers(fit_text, val_text, configs)
    val_scores = fit_score_block(x_fit, y, x_val, members, threads)
    assert val_scores.shape == (len(val), len(RATINGS)) and np.isfinite(val_scores).all()
    return oof, val_scores, fold_id


def tune_offsets(scores, y):
    """The Part A macro-F1 decoder, fitted here on grouped OOF scores only."""
    target = (y - 1) * len(RATINGS)
    offsets = np.zeros(len(RATINGS))
    grid = np.linspace(-3, 3, 61)

    def score_at(candidate):
        pred = (scores + candidate).argmax(axis=1)
        matrix = np.bincount(target + pred, minlength=len(RATINGS) ** 2).reshape(5, 5)
        den = matrix.sum(axis=0) + matrix.sum(axis=1)
        return np.divide(2 * matrix.diagonal(), den, out=np.zeros(5), where=den != 0).mean()

    for _ in range(3):
        for k in range(len(offsets)):
            candidate = offsets.copy()

            def gain(value):
                candidate[k] = value
                return score_at(candidate)

            offsets[k] = max(grid, key=gain)
    return offsets


def text_statistics(texts, platform):
    """Pre-specified statistics from experiment 2; no target passed in."""
    def row(text):
        if platform == "wb":
            text = WB_MARKERS.sub("", text)
        tokens = [w.casefold().replace("’", "'") for w in WORD_RE.findall(text)]
        neg = sum(tok in NEGATIONS[platform] or (platform == "amazon" and tok.endswith("n't"))
                  for tok in tokens)
        values = (neg, neg / max(len(tokens), 1), int(neg > 0))
        return (*values, text.count("!")) if platform == "amazon" else values

    result = np.asarray([row(text) for text in texts], dtype=np.float32)
    assert result.shape == (len(texts), len(STATS[platform]))
    return result


def auxiliary_features(fit, val, platform, threads):
    # Auxiliary features are for the meta-model, not for the base OOF models.
    x_fit, x_val = fit_vectorizers(fit.full_text, val.full_text, [TFIDF])
    with threadpool_limits(limits=threads, user_api="blas"):
        svd = TruncatedSVD(n_components=SVD_DIM, random_state=SEED)
        svd_fit, svd_val = svd.fit_transform(x_fit), svd.transform(x_val)
    return svd_fit, svd_val, text_statistics(fit.full_text, platform), text_statistics(val.full_text, platform)


def stack_matrix(scores, svd, stats, stage):
    blocks = [scores]
    if "+svd" in stage:
        blocks.append(svd)
    if "+stats" in stage:
        blocks.append(stats)
    return np.column_stack(blocks).astype(np.float32, copy=False)


def paired_intervals(y, groups, control, augmented, *, repeats=500):
    """Unadjusted 95% percentile intervals for paired differences by product."""
    _, index = np.unique(groups, return_inverse=True)
    n_groups = index.max() + 1
    width = len(RATINGS)
    n_cells = width**2

    def confusion_by_group(pred):
        keys = index * n_cells + (y - 1) * width + (pred - 1)
        return np.bincount(keys, minlength=n_groups * n_cells).reshape(n_groups, n_cells)

    a, b = confusion_by_group(control), confusion_by_group(augmented)
    distance = np.abs(RATINGS_ARRAY[:, None] - RATINGS_ARRAY).ravel()
    mae_num_delta = (b - a) @ distance
    group_sizes = np.bincount(index)
    rng = np.random.default_rng(SEED)
    deltas = np.empty((repeats, 2))

    def macro_f1(matrix):
        matrix = matrix.reshape(width, width)
        den = matrix.sum(axis=0) + matrix.sum(axis=1)
        return np.divide(2 * matrix.diagonal(), den, out=np.zeros(width), where=den != 0).mean()

    for i in range(repeats):
        weights = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        deltas[i] = (macro_f1(weights @ b) - macro_f1(weights @ a),
                     (weights @ mae_num_delta) / (weights @ group_sizes))
    low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
    return dict(delta_f1_low=low[0], delta_f1_high=high[0],
                delta_mae_low=low[1], delta_mae_high=high[1])


def class_f1(confusion):
    """Per-class F1 from a 5x5 true-by-predicted confusion matrix."""
    confusion = np.asarray(confusion).reshape(len(RATINGS), len(RATINGS))
    den = confusion.sum(axis=0) + confusion.sum(axis=1)
    return np.divide(2 * confusion.diagonal(), den, out=np.zeros(len(RATINGS)), where=den != 0)


def class_intervals(y, groups, control, augmented, *, repeats=500):
    """Paired product-bootstrap intervals for per-class F1 differences."""
    _, index = np.unique(groups, return_inverse=True)
    n_groups = index.max() + 1
    width = len(RATINGS)
    n_cells = width**2

    def confusion_by_group(pred):
        keys = index * n_cells + (y - 1) * width + (pred - 1)
        return np.bincount(keys, minlength=n_groups * n_cells).reshape(n_groups, n_cells)

    a, b = confusion_by_group(control), confusion_by_group(augmented)
    rng = np.random.default_rng(SEED)
    deltas = np.empty((repeats, width))
    for i in range(repeats):
        weights = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        deltas[i] = class_f1(weights @ b) - class_f1(weights @ a)
    low, high = np.quantile(deltas, [0.025, 0.975], axis=0)
    return dict(rating=RATINGS_ARRAY, delta_f1_low=low, delta_f1_high=high,
                delta_f1=class_f1(b.sum(axis=0)) - class_f1(a.sum(axis=0)))


def run(platform, base, out):
    out.mkdir(parents=True, exist_ok=True)
    threads = min(8, len(os.sched_getaffinity(0)))
    fit, val = review_splits(platform)
    y_fit, y_val = fit.rating.to_numpy(dtype=int), val.rating.to_numpy(dtype=int)
    start = perf_counter()
    oof, val_scores, fold_id = score_features(fit, val, platform, base, threads)
    score_sec = perf_counter() - start
    offsets = tune_offsets(oof, y_fit)
    predictions = {
        "standalone_argmax": RATINGS_ARRAY[val_scores.argmax(axis=1)],
        "standalone_offsets": RATINGS_ARRAY[(val_scores + offsets).argmax(axis=1)],
    }
    rows = []

    def record(stage, pred, fit_sec=None, n_features=5, trees=None):
        row = dict(platform=platform, base=base, variant=stage, trees=trees, n_features=n_features,
                   score_sec=score_sec, meta_fit_sec=fit_sec, **metrics(y_val, pred))
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / f"{platform}_{base}.csv", index=False)
        print(f"{platform}/{base}/{stage}: macro-F1={row['macro_f1']:.5f}; "
              f"MAE={row['mae']:.5f}", flush=True)

    for stage, pred in predictions.items():
        record(stage, pred)
    svd_fit, svd_val, stats_fit, stats_val = auxiliary_features(fit, val, platform, threads)
    for stage in STAGES:
        x_fit, x_val = (stack_matrix(*blocks, stage) for blocks in (
            (oof, svd_fit, stats_fit), (val_scores, svd_val, stats_val),
        ))
        model = classifier(META, TREES, threads, 1.0)
        started = perf_counter()
        # Fixed tree budget: the validation labels never participate in fitting.
        model.fit(x_fit, y_fit)
        pred = model.predict(x_val).ravel()
        predictions[stage] = pred
        record(stage, pred, perf_counter() - started, x_fit.shape[1], model.tree_count_)

    np.savez_compressed(
        out / f"{platform}_{base}_scores.npz", oof_scores=oof, oof_fold=fold_id,
        val_scores=val_scores, y_val=y_val, group_val=val.product_id.astype(str).to_numpy(dtype=str),
        offsets=offsets, **predictions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=PLATFORMS, required=True)
    parser.add_argument("--base", choices=BASES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.platform, args.base, args.out)
