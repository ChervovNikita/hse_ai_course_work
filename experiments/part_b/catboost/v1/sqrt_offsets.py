"""Fit SqrtBalanced on fit and tune class-logit shifts on validation."""

import numpy as np
import pandas as pd

from protocol import (
    LABELS, class_summary, fit_catboost, frame_for, linear_control, metrics,
    rank_tfidf_features, transform_top_features,
)


THREADS = 4
SHIFT_LIMIT = 3.0
COARSE_STEP = 0.1
FINE_STEP = 0.02
MAX_PASSES = 10
PREDICTORS = ("Линейный бейзлайн", "Финалист Part A (macro-F1)")
SQRT_MODELS = ("SqrtBalanced без сдвигов", "SqrtBalanced со сдвигами")


def decode(logits, shifts):
    return LABELS[(logits + shifts).argmax(axis=1)]


def tune_joint_shifts(logits, y):
    """Optimize all free shifts by coordinate search, with the 5★ shift fixed at zero."""
    width = len(LABELS)
    if logits.shape != (len(y), width) or not np.isfinite(logits).all():
        raise ValueError("Expected finite validation logits for five classes")
    if not np.isin(y, LABELS).all():
        raise ValueError("Unexpected validation ratings")
    true_indices = (y - 1) * width
    classes = np.arange(width)
    distance = np.abs(LABELS[:, None] - LABELS)
    shifts = np.zeros(width)
    for step in (COARSE_STEP, FINE_STEP):
        for _ in range(MAX_PASSES):
            previous = shifts.copy()
            for k in classes[:-1]:
                other = classes[classes != k]
                other_logits = logits[:, other] + shifts[other]
                winner = other[np.argmax(other_logits, axis=1)]
                best_other = other_logits.max(axis=1)
                current = shifts[k]
                if step == COARSE_STEP:
                    candidates = np.arange(-SHIFT_LIMIT, SHIFT_LIMIT + step / 2, step)
                else:
                    candidates = current + step * np.arange(-5, 6)
                candidates = np.unique(np.clip(np.round(np.r_[current, candidates], 2),
                                               -SHIFT_LIMIT, SHIFT_LIMIT))

                def key(candidate):
                    score = logits[:, k] + candidate
                    # Preserve NumPy argmax's first-class tie behavior.
                    use_k = (score > best_other) | ((score == best_other) & (k < winner))
                    predicted = np.where(use_k, k, winner)
                    matrix = np.bincount(true_indices + predicted, minlength=width**2).reshape(width, width)
                    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
                    f1 = np.divide(2 * matrix.diagonal(), denom, out=np.zeros(width), where=denom != 0)
                    return f1.mean(), -(matrix * distance).sum() / len(y), -abs(candidate - current)

                shifts[k] = max(candidates, key=key)
            if np.array_equal(previous, shifts):
                break
    return shifts


def fit_scope(data, scope, k):
    fit = frame_for(data, scope, "fit")
    validation = frame_for(data, scope, "validation")
    test = frame_for(data, scope, "test")
    print(f"{scope.upper()}: SqrtBalanced на fit, χ²={k:,}; сдвиги подбираем на validation", flush=True)
    ranking = rank_tfidf_features(fit)
    x_fit = transform_top_features(fit.full_text, ranking, k)
    model = fit_catboost(x_fit, fit.rating.to_numpy(dtype=int),
                         auto_class_weights="SqrtBalanced", thread_count=THREADS)
    del x_fit
    np.testing.assert_array_equal(model.classes_, LABELS)
    x_val = transform_top_features(validation.full_text, ranking, k)
    val_logits = model.predict(x_val, prediction_type="RawFormulaVal")
    del x_val
    y_val = validation.rating.to_numpy(dtype=int)
    shifts = tune_joint_shifts(val_logits, y_val)

    x_test = transform_top_features(test.full_text, ranking, k)
    logits = model.predict(x_test, prediction_type="RawFormulaVal")
    plain = model.predict(x_test).ravel().astype(int)
    np.testing.assert_array_equal(plain, decode(logits, np.zeros(len(LABELS))))
    validation_scores = pd.DataFrame([
        summary_row(scope, name, y_val, decode(val_logits, shift))
        for name, shift in zip(SQRT_MODELS, (np.zeros(len(LABELS)), shifts))
    ])
    print(f"{scope.upper()}: сдвиги 1★–5★: {shifts.tolist()}", flush=True)
    return shifts, validation_scores, dict(zip(SQRT_MODELS, (plain, decode(logits, shifts))))


def fit_linear_refs(data):
    """Fit the fixed Part A controls on each platform's fit. Both concatenates predictions."""
    refs = {}
    for scope in ("wb", "amazon"):
        fit = frame_for(data, scope, "fit")
        texts = frame_for(data, scope, "test").full_text
        print(f"{scope.upper()}: линейные контроли на fit", flush=True)
        refs[scope] = {
            name: linear_control(fit, texts, scope, base, threads=THREADS)
            for name, base in zip(PREDICTORS, ("baseline", "part_a"))
        }
    refs["both"] = {
        name: np.concatenate([refs[scope][name] for scope in ("wb", "amazon")])
        for name in PREDICTORS
    }
    return refs


def summary_row(scope, name, y, pred):
    score = metrics(y, pred)
    return dict(test=scope, model=name, n=len(y), macro_f1=score["macro_f1"], mae=score["mae"])


def test_tables(data, results, references, *, model_names=SQRT_MODELS):
    overall, by_class = [], []
    for scope, (_, _, sqrt_predictions) in results.items():
        y = frame_for(data, scope, "test").rating.to_numpy(dtype=int)
        for name, pred in {**references[scope], **sqrt_predictions}.items():
            overall.append(summary_row(scope, name, y, pred))
        per_model = [
            class_summary(y, {f"catboost_{scope}": sqrt_predictions[name]}, {scope: slice(None)})
            .drop(columns=["model", "share_pct"])
            for name in model_names
        ]
        per_scope = per_model[0].merge(per_model[1], on=["test", "rating", "n"], validate="one_to_one",
                                       suffixes=("_plain", "_shifted"))
        per_scope["delta_f1"] = per_scope.f1_shifted - per_scope.f1_plain
        per_scope["delta_mae"] = per_scope.mae_shifted - per_scope.mae_plain
        by_class.append(per_scope)
    return pd.DataFrame(overall), pd.concat(by_class, ignore_index=True)


def offsets_markdown(results, *, model_name="SqrtBalanced"):
    lines = [
        "### Подобранные сдвиги для повторного использования",
        "",
        "Это прибавки к `RawFormulaVal`, по порядку **1★, 2★, 3★, 4★, 5★**. "
        "После прибавления выбираем класс через `argmax`. Сдвиги относятся к моделям "
        f"`{model_name}`, обученным на `fit` в этом эксперименте; для другой модели "
        "их нужно проверять заново.",
        "",
        "| Модель | 1★ | 2★ | 3★ | 4★ | 5★ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scope in results:
        values = " | ".join(f"`{shift:+.2f}`" for shift in results[scope][0])
        lines.append(f"| {scope.upper()} | {values} |")
    return "\n".join(lines)
