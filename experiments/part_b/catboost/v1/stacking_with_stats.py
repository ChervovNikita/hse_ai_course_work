"""Add the frozen text statistics to grouped Part A score stacking."""

from xml.etree import ElementTree as ET

import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from lda_experiment import SHIFT_TREES, fit_catboost, make_pool
from part_a_stacking import prepare_stacking_inputs
from protocol import LABELS, metrics
from sqrt_offsets import decode, tune_joint_shifts
from text_stats_experiment import select_statistics, text_statistics


MODEL = "CatBoost: стекинг + статистики"
PUBLISHED_MODELS = {
    "baseline": "Бейзлайн Part A",
    "final for macro-F1": "Финалист Part A по macro-F1",
    "final for MAE": "Финалист Part A по MAE",
}
SELECTED_STATS = {
    "wb": ("negation_share", "negation_count", "has_negation", "words", "chars", "punct_?", "emoji_count"),
    "amazon": ("negation_share", "negation_count", "has_negation", "punct_!", "words", "punct_.",
               "chars", "punct_'"),
}


def published_part_a_metrics(notebook_path):
    """Read the published full-train test table; do not refit or retune Part A."""
    notebook = nbformat.read(notebook_path, as_version=4)
    cell = next(cell for cell in notebook.cells if cell.id == "2f02cbbd")
    tables = [html for output in cell.outputs
              if "<table" in (html := output.get("data", {}).get("text/html", ""))]
    html, = tables
    table = ET.fromstring(html[html.index("<table"):html.index("</table>") + len("</table>")])
    columns = [th.text for th in table.findall("thead/tr/th") if th.text]
    rows = []
    platform = None
    for row in table.findall("tbody/tr"):
        headers = [th.text for th in row.findall("th")]
        if len(headers) == 2:
            platform, _ = headers
        model = headers[-1]
        if platform in SELECTED_STATS and model in PUBLISHED_MODELS:
            values = [float(td.text) for td in row.findall("td")]
            rows.append(dict(platform=platform, model=PUBLISHED_MODELS[model], **dict(zip(columns, values))))
    scores = pd.DataFrame(rows)
    if len(scores) != len(SELECTED_STATS) * len(PUBLISHED_MODELS) or scores.duplicated(["platform", "model"]).any():
        raise ValueError(f"Incomplete published Part A table: {notebook_path}")
    return scores


def run_platform(fit, validation, test, platform):
    fit_stats, _ = select_statistics(fit, platform)
    selected = SELECTED_STATS[platform]
    if tuple(fit_stats.columns) != selected or not fit_stats.index.equals(fit.index):
        raise ValueError(f"{platform}: fit statistics do not match the previous experiment")

    y_fit, evaluation, oof, eval_scores, shared_fit, shared_eval, fit_lda, eval_lda = (
        prepare_stacking_inputs(fit, validation, test, platform)
    )
    eval_stats = text_statistics(evaluation.full_text, platform).loc[:, list(selected)]
    fit_dense = np.column_stack((fit_lda, oof, fit_stats.to_numpy(dtype=np.float32)))
    eval_dense = np.column_stack((eval_lda, eval_scores, eval_stats.to_numpy(dtype=np.float32)))
    del fit_lda, eval_lda, fit_stats, eval_stats, oof, eval_scores
    print(f"{platform}: {MODEL}; SqrtBalanced, {SHIFT_TREES} деревьев, depth=6", flush=True)
    model = fit_catboost(
        shared_fit, y_fit, fit_dense, iterations=SHIFT_TREES, auto_class_weights="SqrtBalanced",
    )
    del shared_fit, fit_dense
    np.testing.assert_array_equal(model.classes_, LABELS)
    logits = model.predict(make_pool(shared_eval, eval_dense), prediction_type="RawFormulaVal")
    shifts = tune_joint_shifts(logits[:len(validation)], validation.rating.to_numpy(dtype=int))
    print(f"{platform}: сдвиги 1★–5★: {shifts.tolist()}", flush=True)
    pred = decode(logits[len(validation):], shifts)
    return test_metrics(platform, test.rating.to_numpy(dtype=int), pred, shifts)


def test_metrics(platform, y, pred, shifts):
    scores = metrics(y, pred)
    overall = dict(platform=platform, model=MODEL, train_partition="fit",
                   macro_f1=scores["macro_f1"], mae=scores["mae"])
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=LABELS, zero_division=0,
    )
    per_star = pd.DataFrame({
        "platform": platform, "rating": LABELS, "n": support,
        "precision": precision, "recall": recall, "f1": f1,
        "mae": [np.abs(y[y == label] - pred[y == label]).mean() if n else np.nan
                for label, n in zip(LABELS, support)],
    })
    return overall, per_star, shifts


def comparison_tables(results, published):
    overall = pd.DataFrame([result[0] for result in results.values()])
    per_star = pd.concat([result[1] for result in results.values()], ignore_index=True)
    refs = published.assign(train_partition="train")
    score_columns = ["platform", "model", "train_partition", "macro_f1", "mae"]
    comparison = pd.concat((overall, refs[score_columns]), ignore_index=True).sort_values(
        "platform", key=lambda s: s.map({platform: i for i, platform in enumerate(results)}),
        kind="stable", ignore_index=True,
    )

    f1_columns = [f"f1_{rating}" for rating in LABELS]
    published_f1 = refs.melt(id_vars=["platform", "model"], value_vars=f1_columns, var_name="rating", value_name="f1")
    published_f1["rating"] = published_f1.rating.str.removeprefix("f1_").astype(int)
    published_f1 = published_f1.pivot(index=["platform", "rating"], columns="model", values="f1").reset_index()
    published_names = [PUBLISHED_MODELS[model] for model in PUBLISHED_MODELS]
    published_f1 = published_f1.rename(columns={name: f"F1: {name}" for name in published_names})
    per_star = per_star.merge(published_f1, on=["platform", "rating"], validate="one_to_one")
    offsets = pd.DataFrame.from_dict({p: result[2] for p, result in results.items()}, orient="index",
                                     columns=[f"{label}★" for label in LABELS])
    return comparison, per_star, offsets
