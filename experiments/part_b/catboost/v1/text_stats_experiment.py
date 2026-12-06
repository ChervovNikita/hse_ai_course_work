"""Fit-only Spearman selection of textual statistics, followed by CatBoost."""

import re
from collections import Counter

import emoji
import numpy as np
import pandas as pd

from lda_experiment import (
    SHIFT_TREES, THREADS, balanced_rows, fit_catboost, make_pool, prepare_counts, prepare_shared,
    topic_features,
)
from part_a_stacking import TOPICS
from protocol import LABELS, linear_control, metrics
from score_stacking import (
    NEGATIONS, WB_MARKERS, WORD_RE, base_spec, fit_score_block, fit_vectorizers, normalize_part_a,
)
from sqrt_offsets import decode, tune_joint_shifts


THRESHOLD = 0.1
PUNCTUATION = tuple("!?.…,;:-–—()[]«»\"'’/\\")
SENTENCE_BOUNDARY = re.compile(r"(?<!\d)\.|\.(?!\d)|[!?…]+|\n+")
DEFINITIONS = {
    "chars": "Число символов после strip(), включая внутренние пробелы",
    "words": "Число слов по WORD_RE (буквы, допустим внутренний апостроф)",
    "sentences": "Число фрагментов с хотя бы одним словом между границами предложений",
    "emoji_count": "Число эмодзи по emoji.emoji_count",
    "uppercase_word_share": "Слова из заглавных букв (от 2 букв) / max(число слов, 1)",
    "negation_count": "Число слов из словаря отрицаний; на Amazon также окончания n't",
    "negation_share": "Число отрицаний / max(число слов, 1)",
    "has_negation": "1, если есть хотя бы одно отрицание, иначе 0",
    **{f"punct_{char}": f"Число вхождений символа {char!r}" for char in PUNCTUATION},
}
BASELINE = "Линейный бейзлайн"
PART_A = "Финалист Part A"
CATBOOST = "CatBoost + текстовые статистики"


def text_statistics(texts, platform):
    """Only deterministic transforms of each individual review."""
    negatives = NEGATIONS[platform]

    def row(text):
        if platform == "wb":
            text = WB_MARKERS.sub("", text)
        text = text.strip()
        words = WORD_RE.findall(text)
        tokens = [word.casefold().replace("’", "'") for word in words]
        negation_count = sum(token in negatives or (platform == "amazon" and token.endswith("n't"))
                             for token in tokens)
        punctuation_counts = Counter(text)
        return (
            len(text), len(words),
            sum(bool(WORD_RE.search(segment)) for segment in SENTENCE_BOUNDARY.split(text)),
            emoji.emoji_count(text),
            sum(word.isupper() and sum(char.isalpha() for char in word) >= 2 for word in words)
            / max(len(words), 1),
            negation_count, negation_count / max(len(words), 1), int(negation_count > 0),
            *(punctuation_counts[char] for char in PUNCTUATION),
        )

    return pd.DataFrame(np.asarray([row(text) for text in texts], dtype=np.float32), columns=list(DEFINITIONS))


def select_statistics(fit, platform):
    features = text_statistics(fit.full_text, platform)
    ratings = pd.Series(fit.rating.to_numpy(dtype=int), index=features.index, dtype=float)
    nonconstant = features.nunique().gt(1)
    # Spearman is Pearson on midranks. Leave rho undefined on constant columns.
    rho = features.loc[:, nonconstant].rank(method="average").corrwith(ratings.rank(method="average"))
    report = pd.DataFrame({
        "platform": platform,
        "feature": list(DEFINITIONS),
        "definition": list(DEFINITIONS.values()),
        "n_fit": len(features),
        "rho_spearman": rho.reindex(DEFINITIONS).to_numpy(),
        "share_nonzero": features.ne(0).mean().to_numpy(),
    })
    report["abs_rho"] = report.rho_spearman.abs()
    report["selected"] = report.abs_rho.gt(THRESHOLD)
    report = report.sort_values("abs_rho", ascending=False, kind="stable", ignore_index=True)
    selected = report.loc[report.selected, "feature"].tolist()
    print(f"{platform}: |ρ| > {THRESHOLD}: {len(selected)}/{len(DEFINITIONS)} — {selected}", flush=True)
    features.index = fit.index
    return features.loc[:, selected], report


def part_a_predictions(fit, evaluation_text, y_val, platform):
    """Reuse the fixed Part A text/model recipe and pick its decoder on validation only."""
    configs, members = base_spec(platform, "part_a")
    fit_text = fit.full_text
    if platform == "amazon":
        fit_text = fit_text.map(normalize_part_a)
        evaluation_text = evaluation_text.map(normalize_part_a)
    x_fit, x_eval = fit_vectorizers(fit_text, evaluation_text, configs)
    scores = fit_score_block(x_fit, fit.rating.to_numpy(dtype=int), x_eval, members, THREADS)
    offsets = tune_joint_shifts(scores[:len(y_val)], y_val)
    return decode(scores[len(y_val):], offsets)


def run_platform(fit, validation, test, fit_stats, platform):
    fit_groups, val_groups, test_groups = (set(part.product_id) for part in (fit, validation, test))
    if fit_groups & val_groups or fit_groups & test_groups or val_groups & test_groups:
        raise ValueError(f"{platform}: products overlap across fit, validation and test")
    if not fit_stats.index.equals(fit.index):
        raise ValueError(f"{platform}: text statistics must correspond to fit rows")
    y_fit = fit.rating.to_numpy(dtype=int)
    y_val = validation.rating.to_numpy(dtype=int)
    evaluation = pd.concat((validation[["full_text"]], test[["full_text"]]), ignore_index=True)
    print(f"{platform}: TF-IDF + χ² + SVD и LDA({TOPICS[platform]}) на fit", flush=True)
    shared_fit, shared_eval = prepare_shared(fit, evaluation, platform)
    fit_counts, eval_counts = prepare_counts(fit, evaluation)
    fit_lda, eval_lda = topic_features(
        fit_counts, eval_counts, balanced_rows(y_fit), TOPICS[platform],
    )
    del fit_counts, eval_counts
    eval_stats = text_statistics(evaluation.full_text, platform).loc[:, fit_stats.columns]
    fit_dense = np.column_stack((fit_lda, fit_stats.to_numpy(dtype=np.float32)))
    eval_dense = np.column_stack((eval_lda, eval_stats.to_numpy(dtype=np.float32)))
    del fit_lda, eval_lda, eval_stats

    print(f"{platform}: CatBoost + текстовые статистики, SqrtBalanced, {SHIFT_TREES} деревьев", flush=True)
    model = fit_catboost(
        shared_fit, y_fit, fit_dense, iterations=SHIFT_TREES, auto_class_weights="SqrtBalanced",
    )
    np.testing.assert_array_equal(model.classes_, LABELS)
    del shared_fit, fit_dense
    logits = model.predict(make_pool(shared_eval, eval_dense), prediction_type="RawFormulaVal")
    del model, shared_eval, eval_dense
    shifts = tune_joint_shifts(logits[:len(validation)], y_val)
    cat_pred = decode(logits[len(validation):], shifts)
    print(f"{platform}: сдвиги CatBoost 1★–5★: {shifts.tolist()}", flush=True)

    print(f"{platform}: линейный бейзлайн и финалист Part A на fit", flush=True)
    predictions = {
        BASELINE: linear_control(fit, test.full_text, platform, "baseline", threads=THREADS),
        PART_A: part_a_predictions(fit, evaluation.full_text, y_val, platform),
        CATBOOST: cat_pred,
    }
    y_test = test.rating.to_numpy(dtype=int)
    overall, per_class = [], []
    for name, pred in predictions.items():
        scores = metrics(y_test, pred)
        overall.append(dict(platform=platform, model=name, n=len(y_test),
                            macro_f1=scores["macro_f1"], mae=scores["mae"]))
        for rating in LABELS:
            mask = y_test == rating
            n = int(mask.sum())
            per_class.append(dict(platform=platform, model=name, rating=rating, n=n, f1=scores[f"f1_{rating}"],
                                  mae=np.abs(y_test[mask] - pred[mask]).mean() if n else np.nan))
    return pd.DataFrame(overall), pd.DataFrame(per_class), shifts
