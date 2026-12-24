"""Compare Part A and CatBoost with and without grouped out-of-fold Part A scores."""

import numpy as np
import pandas as pd

from lda_experiment import (
    SHIFT_TREES, THREADS, balanced_rows, fit_catboost, make_pool, prepare_counts, prepare_shared,
    topic_features,
)
from protocol import LABELS, metrics
from score_stacking import FOLDS, paired_intervals, score_features
from sqrt_offsets import decode, tune_joint_shifts


TOPICS = {"wb": 32, "amazon": 16}
LINEAR = "Финалист Part A"
CONTROL = "CatBoost без скоров Part A"
STACKED = "CatBoost + 5 скоров Part A"


def prepare_stacking_inputs(fit, validation, test, platform):
    """Prepare common fit-only text features and grouped OOF scores."""
    partitions = (fit, validation, test)
    if any(part.product_id.isna().any() for part in partitions):
        raise ValueError(f"{platform}: missing product_id")
    fit_groups, val_groups, test_groups = (set(part.product_id) for part in partitions)
    if fit_groups & val_groups or fit_groups & test_groups or val_groups & test_groups:
        raise ValueError(f"{platform}: products overlap across fit, validation and test")
    y_fit = fit.rating.to_numpy(dtype=int)

    # Evaluation inputs contain text only, and the linear first level is fitted exclusively on fit.
    evaluation = pd.concat((validation[["full_text"]], test[["full_text"]]), ignore_index=True)
    print(f"{platform}: Part A — {FOLDS} OOF-фолда, затем обучение на полном fit", flush=True)
    oof_scores, eval_scores, fold_id = score_features(fit, evaluation, platform, "part_a", THREADS)
    if (oof_scores.shape != (len(fit), len(LABELS))
            or eval_scores.shape != (len(evaluation), len(LABELS))
            or not np.isfinite(oof_scores).all()
            or not np.isfinite(eval_scores).all()
            or set(fold_id) != set(range(FOLDS))):
        raise ValueError(f"{platform}: invalid Part A scores or incomplete OOF folds")
    # Independently verify that all reviews for each product got the same holdout fold.
    folds_per_product = pd.Series(fold_id).groupby(fit.product_id.to_numpy()).nunique()
    if not folds_per_product.eq(1).all():
        raise ValueError(f"{platform}: a product spans multiple OOF folds")
    print(f"{platform}: OOF покрывает {len(oof_scores):,} отзывов; "
          f"размеры фолдов {np.bincount(fold_id).tolist()}", flush=True)

    print(f"{platform}: TF-IDF + χ² + SVD и LDA({TOPICS[platform]}) на fit", flush=True)
    shared_fit, shared_eval = prepare_shared(fit, evaluation, platform)
    fit_counts, eval_counts = prepare_counts(fit, evaluation)
    fit_lda, eval_lda = topic_features(
        fit_counts, eval_counts, balanced_rows(y_fit), TOPICS[platform],
    )
    return y_fit, evaluation, oof_scores, eval_scores, shared_fit, shared_eval, fit_lda, eval_lda


def run_platform(fit, validation, test, platform):
    """Train on fit, tune only class shifts on validation, evaluate only on test."""
    y_fit, _, oof_scores, eval_scores, shared_fit, shared_eval, fit_lda, eval_lda = (
        prepare_stacking_inputs(fit, validation, test, platform)
    )
    y_val = validation.rating.to_numpy(dtype=int)
    logits = {LINEAR: eval_scores}
    for model_name, with_scores in ((CONTROL, False), (STACKED, True)):
        print(f"{platform}: {model_name}; SqrtBalanced, {SHIFT_TREES} деревьев, depth=6", flush=True)
        fit_dense = np.column_stack((fit_lda, oof_scores)) if with_scores else fit_lda
        eval_dense = np.column_stack((eval_lda, eval_scores)) if with_scores else eval_lda
        model = fit_catboost(
            shared_fit, y_fit, fit_dense, iterations=SHIFT_TREES, auto_class_weights="SqrtBalanced",
        )
        np.testing.assert_array_equal(model.classes_, LABELS)
        logits[model_name] = model.predict(make_pool(shared_eval, eval_dense), prediction_type="RawFormulaVal")
        del model, fit_dense, eval_dense
    del shared_fit, shared_eval, fit_lda, eval_lda

    print(f"{platform}: подбираем сдвиги на validation, считаем метрики на test", flush=True)
    shifts = {name: tune_joint_shifts(scores[:len(validation)], y_val) for name, scores in logits.items()}
    predictions = {name: decode(scores[len(validation):], shifts[name]) for name, scores in logits.items()}
    return summarize_test(platform, test, predictions, shifts)


def summarize_test(platform, test, predictions, shifts):
    y_test = test.rating.to_numpy(dtype=int)
    scores = {name: metrics(y_test, pred) for name, pred in predictions.items()}
    overall = pd.DataFrame([
        dict(platform=platform, model=name, n=len(y_test), macro_f1=value["macro_f1"], mae=value["mae"])
        for name, value in scores.items()
    ])
    per_star = pd.DataFrame([
        {"platform": platform, "rating": rating, "n": int((y_test == rating).sum()),
         **{name: value[f"f1_{rating}"] for name, value in scores.items()}}
        for rating in LABELS
    ])
    deltas = pd.DataFrame([
        dict(platform=platform, control=name,
             delta_f1=scores[STACKED]["macro_f1"] - scores[name]["macro_f1"],
             delta_mae=scores[STACKED]["mae"] - scores[name]["mae"],
             **paired_intervals(y_test, test.product_id.to_numpy(), predictions[name], predictions[STACKED],
                                repeats=1_000))
        for name in (CONTROL, LINEAR)
    ])
    offsets = pd.DataFrame([
        dict(platform=platform, model=name, **{f"{rating}★": score for rating, score in zip(LABELS, values)})
        for name, values in shifts.items()
    ])
    return overall, per_star, deltas, offsets
