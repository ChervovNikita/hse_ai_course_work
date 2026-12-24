"""Implementation shared by experiments_0.ipynb and the command line."""

import argparse
import os
import runpy
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool, __version__ as catboost_version
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PLATFORMS = ("wb", "amazon")
TYPES = (*PLATFORMS, "combined")
RATINGS = (1, 2, 3, 4, 5)
SIZES = {"wb": (191457, 50138, 241595, 58127), "amazon": (192532, 46766, 239298, 60736)}


def experiment_config():
    return dict(
        iterations=int(os.environ.get("CATBOOST_EXP0_ITERATIONS", "30")),
        patience=int(os.environ.get("CATBOOST_EXP0_PATIENCE", "12")),
    )


def search_profile(kind):
    cores = len(os.sched_getaffinity(0))
    # The wider feature space exhausted RAM with deeper trees.
    if kind == "wb":
        return dict(depths=(4, 6, 8), threads=min(12, cores), rsm=0.05)
    return dict(depths=(3, 4), threads=min(6, cores), rsm=0.02)


def load_splits():
    prepare = runpy.run_path(str(ROOT / "ml" / "prepare_splits.py"))
    parts = {split: {} for split in ("fit", "validation", "train", "test")}
    for platform in PLATFORMS:
        with chdir(ROOT):
            reviews = prepare[f"load_{platform}"]()
        train, test = prepare["split"](reviews)
        fit, validation = prepare["split"](train)
        assert tuple(map(len, (fit, validation, train, test))) == SIZES[platform]
        for left, right in ((fit, validation), (train, test)):
            assert not set(left.product_id) & set(right.product_id)
        for split, frame in zip(parts, (fit, validation, train, test)):
            parts[split][platform] = frame[["full_text", "rating"]]
    return parts


def metrics(y, pred):
    by_rating = f1_score(y, pred, labels=RATINGS, average=None, zero_division=0)
    return {
        "macro_f1": float(by_rating.mean()),
        "mae": mean_absolute_error(y, pred),
        "accuracy": accuracy_score(y, pred),
        **{f"f1_{rating}": value for rating, value in zip(RATINGS, by_rating)},
    }


def prepare_pools(parts, kind, train_split, eval_split, threads):
    names = PLATFORMS if kind == "combined" else (kind,)
    training, evaluation = (
        pd.concat([parts[split][name] for name in names], keys=names)
        for split in (train_split, eval_split)
    )
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_features=200_000,
        sublinear_tf=True, binary=False, dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(training.full_text).tocsr()
    x_eval = vectorizer.transform(evaluation.full_text).tocsr()
    n_features = x_train.shape[1]
    y_train = training.rating.to_numpy(dtype=int)
    y_eval = evaluation.rating.to_numpy(dtype=int)
    assert set(y_train) == set(RATINGS)
    train_pool = Pool(x_train, label=y_train, thread_count=threads)
    eval_pool = Pool(x_eval, label=y_eval, thread_count=threads)
    del x_train, x_eval

    # Learn borders from the training rows only and reuse them across trials.
    with TemporaryDirectory() as tmp:
        borders = str(Path(tmp) / "borders.tsv")
        train_pool.quantize(border_count=16, random_seed=0)
        train_pool.save_quantization_borders(borders)
        eval_pool.quantize(input_borders=borders)
    return train_pool, eval_pool, y_eval, evaluation.index.get_level_values(0), n_features


def classifier(params, iterations, threads, rsm):
    metric = "TotalF1:average=Macro"
    if params["auto_class_weights"] != "None":
        metric += ";use_weights=false"
    return CatBoostClassifier(
        **params, iterations=iterations, thread_count=threads, rsm=rsm,
        loss_function="MultiClass", eval_metric=metric,
        task_type="CPU", boosting_type="Plain", random_seed=0,
        allow_writing_files=False, verbose=False,
    )


def candidate_grid(winner=None, *, depths=(4, 6, 8)):
    if winner is None:
        return [dict(depth=depth, learning_rate=0.05, auto_class_weights="None", l2_leaf_reg=3)
                for depth in depths]
    return [
        dict(winner, learning_rate=0.1),
        dict(winner, auto_class_weights="SqrtBalanced"),
        dict(winner, auto_class_weights="Balanced"),
        dict(winner, l2_leaf_reg=10),
    ]


def best_trial(rows):
    return max(rows, key=lambda row: (row["macro_f1"], -row["mae"], -row["trees"]))


def readme_table(results):
    names = {"wb": "Wildberries", "amazon": "Amazon", "combined": "WB + Amazon"}
    columns = [
        "Модель", "Тест", "F1 val", "F1 test", "MAE", "Accuracy",
        "F1 1★", "F1 2★", "F1 3★", "F1 4★", "F1 5★",
        "depth", "rate", "L2", "Веса", "Деревья",
    ]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in results.itertuples():
        scores = (row.val_macro_f1, row.macro_f1, row.mae, row.accuracy,
                  row.f1_1, row.f1_2, row.f1_3, row.f1_4, row.f1_5)
        cells = [names[row.kind], names[row.test_on], *(f"{val:.4f}" for val in scores),
                 str(row.depth), str(row.learning_rate), str(row.l2_leaf_reg),
                 str(row.auto_class_weights), str(row.trees)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def publish_readme(results, config):
    path = HERE / "README.md"
    start, end = "<!-- experiments_0_results -->", "<!-- /experiments_0_results -->"
    original = path.read_text()
    before, after = original.split(start, 1)[0], original.split(end, 1)[1]
    details = (f"CatBoost {catboost_version}; лимит `{config['iterations']}` деревьев на прогон, "
               f"ранняя остановка через `{config['patience']}` итераций без улучшения. "
               "Выбраны лучшие варианты внутри сетки каждой модели.")
    path.write_text(f"{before}{start}\n{details}\n\n{readme_table(results)}\n{end}{after}")


def run_type(parts, kind, out, *, iterations, patience, threads, rsm, depths=(4, 6, 8), pilot=False):
    start = perf_counter()
    train_pool, eval_pool, y, _, n_features = prepare_pools(
        parts, kind, "fit", "validation", threads,
    )
    print(f"{kind}: prepared {n_features:,} features in {perf_counter() - start:.1f}s", flush=True)
    trials = []

    def trial(params, stage):
        start = perf_counter()
        model = classifier(params, iterations, threads, rsm)
        model.fit(train_pool, eval_set=eval_pool, use_best_model=True, early_stopping_rounds=patience)
        pred = model.predict(eval_pool).ravel()
        row = dict(
            kind=kind, stage=stage, **params, trees=model.tree_count_, n_features=n_features,
            fit_sec=perf_counter() - start, **metrics(y, pred),
        )
        print(f"{kind}: {params}, trees={row['trees']}, F1={row['macro_f1']:.5f}, "
              f"fit={row['fit_sec']:.1f}s", flush=True)
        trials.append(row)
        pd.DataFrame(trials).to_csv(out / f"validation_{kind}.csv", index=False)

    candidates = candidate_grid(depths=depths)
    if pilot:
        trial(candidates[1], "pilot")
        return
    for params in candidates:
        trial(params, "depth")
    keys = tuple(candidates[0])
    anchor = {key: best_trial(trials)[key] for key in keys}
    for params in candidate_grid(anchor):
        trial(params, "refine")
    winner = best_trial(trials)
    del train_pool, eval_pool

    train_pool, eval_pool, y, platforms, n_features = prepare_pools(
        parts, kind, "train", "test", threads,
    )
    start = perf_counter()
    params = {key: winner[key] for key in keys}
    model = classifier(params, winner["trees"], threads, rsm)
    model.fit(train_pool)
    fit_sec = perf_counter() - start
    pred = model.predict(eval_pool).ravel()
    scopes = ("combined", *PLATFORMS) if kind == "combined" else (kind,)
    rows = []
    for scope in scopes:
        mask = np.ones(len(y), dtype=bool) if scope == kind else platforms == scope
        rows.append(dict(
            kind=kind, test_on=scope, n_test=int(mask.sum()), n_features=n_features,
            val_macro_f1=winner["macro_f1"], **params, trees=winner["trees"],
            fit_sec=fit_sec, **metrics(y[mask], pred[mask]),
        ))
    pd.DataFrame(rows).to_csv(out / f"test_{kind}.csv", index=False)
    print(f"{kind}: test macro-F1={rows[0]['macro_f1']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = experiment_config()
    parser.add_argument("--types", nargs="+", choices=TYPES, default=TYPES)
    parser.add_argument("--iterations", type=int, default=defaults["iterations"])
    parser.add_argument("--patience", type=int, default=defaults["patience"])
    parser.add_argument("--threads", type=int)
    parser.add_argument("--rsm", type=float)
    parser.add_argument("--depths", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"CatBoost {catboost_version}; {args}", flush=True)
    parts = load_splits()
    for kind in args.types:
        profile = search_profile(kind)
        profile.update({key: getattr(args, key) for key in profile if getattr(args, key) is not None})
        print(f"{kind}: {profile}", flush=True)
        run_type(parts, kind, args.out, iterations=args.iterations, patience=args.patience,
                 pilot=args.pilot, **profile)


if __name__ == "__main__":
    main()
