"""Part B notebook recipes, with the same core fields as Part A.

An exp_id identifies one training recipe on one dataset, not an evaluation
or a public database ID. When a recipe was trained on both fit and train,
only its fit version is listed. Named diagnostic/artifact fits are included;
reusing a control, CV internals, tree prefixes and alternative decoders for
the same fit are not new entries.
"""

from copy import deepcopy

DATASETS = ('wb', 'amazon')
BASE_FEATURES = {
    'text': 'full', 'word': [1, 2], 'min_df': 3, 'max_features': 200_000,
    'sublinear': True, 'binary': False, 'dtype': 'float32',
}
SPLIT = {'group_by': 'product_id', 'seed': 0, 'test_size': 0.2, 'validation_size': 0.2}
CHI2_GRID = (100, 1_000, 5_000)
SVD_GRID = (256, 512, 1_024)
LDA_GRID = (0, 16, 32, 64)
CHI2_WINNER = {'wb': 1_000, 'amazon': 5_000}
SVD_WINNER = {'wb': 1_024, 'amazon': 256}
LDA_CHI2 = {'wb': 1_000, 'amazon': 500}
LDA_WINNER = {'wb': 32, 'amazon': 16}
STATS = {
    'wb': ['negation_share', 'negation_count', 'has_negation', 'words', 'chars', 'punct_?', 'emoji_count'],
    'amazon': ['negation_share', 'negation_count', 'has_negation', 'punct_!', 'words',
               'punct_.', 'chars', "punct_'"],
}
SHIFT5 = {
    'score_type': 'RawFormulaVal', 'class_label': 5, 'tuned_on': 'validation',
    'objective': 'min_mae', 'max_macro_f1_drop': 0.005,
}
JOINT = {
    'score_type': 'RawFormulaVal', 'tuned_on': 'validation', 'objective': 'max_macro_f1_then_min_mae',
    'fixed_class': 5, 'limit': 3.0, 'steps': [0.1, 0.02], 'max_passes_per_step': 10,
}
LINEAR_OOF = {
    'method': 'GroupKFold', 'n_splits': 3, 'group_by': 'product_id',
    'vectorizer_fit': 'training_fold',
}


def exp(dataset, exp_id, notebook, group, note, *, trained_on, features, model,
        imbalance, decode='argmax', decode_params=None, evaluation_splits=None):
    """Keep the Part A flat recipe keys; provenance and split are explicit."""
    return deepcopy({
        'exp_id': f'{exp_id}_{"wb" if dataset == "wb" else "am"}',
        'dataset': dataset,
        'dataset_version': f'{dataset}-v1',
        'notebook': notebook,
        'group': group,
        'note': note,
        'features': features,
        'model': model,
        'imbalance': imbalance,
        'filters': [],
        'decode': decode,
        'decode_params': decode_params or {},
        'trained_on': trained_on,
        'split': SPLIT,
        'evaluation_splits': evaluation_splits or ['validation' if trained_on == 'fit' else 'test'],
    })


def cat_features(k, *, svd=None, topics=0, rare=False, stats=None, stack=None):
    features = {
        **BASE_FEATURES, 'select_k': k, 'selection': {'method': 'chi2', 'input': 'binary_presence'},
    }
    if rare:
        features['rare_terms'] = {
            'selected_on': 'fit', 'labels': [2, 3, 4], 'alpha': 0.05, 'correction': 'bonferroni',
            'min_expected_count': 5,
        }
    if svd:
        features['svd'] = {'n_components': svd, 'fit_rank': 1_024, 'n_iter': 3, 'random_state': 0}
    if topics:
        features['lda'] = {
            'n_components': topics, 'learning_method': 'online', 'max_iter': 5,
            'batch_size': 1_024, 'max_doc_update_iter': 30, 'random_state': 0,
            'count_vectorizer': {'min_df': 20, 'max_df': 0.6, 'max_features': 15_000, 'dtype': 'float32'},
            'training_sample': {'balance': 'equal_per_rating', 'max_per_rating': 5_000},
        }
    if stack:
        features['stack'] = stack
    if stats:
        features['text_statistics'] = {
            'selected_on': 'fit', 'method': 'abs_spearman_gt', 'threshold': 0.1, 'columns': stats,
        }
    return features


def cat(dataset, exp_id, notebook, note, features, *, weights='None', trained_on='fit',
        decode='argmax', decode_params=None, evaluation_splits=None, **params):
    return exp(
        dataset, exp_id, notebook, 'catboost', note, trained_on=trained_on, features=features,
        model={'name': 'catboost', 'iterations': 1_000, 'loss_function': 'MultiClass', **params},
        imbalance=weights, decode=decode, decode_params=decode_params, evaluation_splits=evaluation_splits,
    )


def finalist(dataset):
    """Part A macro-F1 finalist used as a control and a stacking block."""
    features = {**BASE_FEATURES, 'min_df': 2, 'max_features': None}
    if dataset == 'wb':
        return {**features, 'char': [2, 5], 'char_max_features': 300_000}, {
            'name': 'logreg', 'C': 0.5, 'max_iter': 1_000,
        }
    return {**features, 'text': 'clean', 'word': [1, 3]}, {
        'name': 'ensemble', 'members': [
            {'name': 'logreg', 'C': 1.0, 'max_iter': 1_000, 'power': 0.0},
            {'name': 'sgd', 'loss': 'log_loss', 'alpha': 3e-6, 'random_state': 0, 'power': 0.5},
            {'name': 'linsvc', 'C': 0.1, 'power': 0.5},
        ],
        'aggregation': 'mean_after_scaling_by_member_train_score_std',
    }


def baseline_experiments(dataset):
    return [
        exp(dataset, 'lr_fit', 'experiments_baseline.ipynb', 'linear', 'Part A f02_word12 baseline',
            trained_on='fit', features=BASE_FEATURES, model={'name': 'logreg', 'C': 2.0, 'max_iter': 1_000},
            imbalance='balanced'),
    ]


def chi2_experiments(dataset):
    notebook = 'catboost/v1/experiments_0.ipynb'
    features = cat_features(CHI2_WINNER[dataset])
    linear_features, linear_model = finalist(dataset)
    return [
        cat(dataset, f'chi{k}', notebook, 'Chi-square grid, no class reweighting', cat_features(k))
        for k in CHI2_GRID
    ] + [
        cat(dataset, 'bal_fit', notebook, 'Balanced validation run with best chi-square size', features,
            weights='Balanced'),
        cat(dataset, 'bal_art', notebook, 'Fit saved for confusion analysis and 5-star shift', features,
            weights='Balanced', decode='shift_5', decode_params={**SHIFT5, 'also_evaluated': ['argmax']},
            evaluation_splits=['validation', 'test']),
        cat(dataset, 'rare', notebook, 'Balanced plus rare-class terms selected on fit',
            cat_features(CHI2_WINNER[dataset], rare=True), weights='Balanced', trained_on='train', thread_count=4),
        cat(dataset, 'sqrt_fit', notebook, 'SqrtBalanced with joint class shifts', features,
            weights='SqrtBalanced', thread_count=4, decode='joint_shift',
            decode_params={**JOINT, 'also_evaluated': ['argmax']}, evaluation_splits=['validation', 'test']),
        exp(dataset, 'lin_fit', notebook, 'linear', 'Part A macro-F1 finalist control',
            trained_on='fit', features=linear_features, model=linear_model, imbalance='none',
            decode='bias', decode_params={
                'tuned_on': 'training_oof', 'folds': {**LINEAR_OOF, 'vectorizer_fit': 'full_training'},
            }, evaluation_splits=['test']),
    ]


def svd_experiments(dataset):
    notebook = 'catboost/v1/experiments_1.ipynb'
    k = CHI2_WINNER[dataset]
    params = {'task_type': 'CPU', 'thread_count': 4, 'quantize_seed': 0}
    return [
        cat(dataset, f'svd{count}', notebook, 'SVD validation grid', cat_features(k, svd=count),
            weights='Balanced', decode='shift_5', decode_params={**SHIFT5, 'also_evaluated': ['argmax']},
            **params)
        for count in SVD_GRID
    ]


def error_analysis_experiments(dataset):
    return [
        cat(dataset, 'bal_diag', 'catboost/v1/experiments_2.ipynb', 'Refit for validation error examples',
            cat_features(CHI2_WINNER[dataset]), weights='Balanced', thread_count=4),
    ]


def lda_features(dataset, topics, **extra):
    return cat_features(LDA_CHI2[dataset], svd=SVD_WINNER[dataset], topics=topics, **extra)


LDA_CAT_PARAMS = {'depth': 6, 'learning_rate': 0.1, 'task_type': 'CPU', 'random_seed': 0, 'quantize_seed': 0}


def lda_experiments(dataset):
    notebook = 'catboost/v1/experiments_3.ipynb'
    best = LDA_WINNER[dataset]
    return [
        cat(dataset, f'lda{topics}', notebook, 'LDA validation grid (0 is the no-LDA control)',
            lda_features(dataset, topics), weights='Balanced', iterations=500, **LDA_CAT_PARAMS)
        for topics in LDA_GRID
    ] + [
        cat(dataset, 'lda_shift', notebook, 'LDA winner on fit with SqrtBalanced and joint shifts',
            lda_features(dataset, best), weights='SqrtBalanced', decode='joint_shift',
            decode_params={**JOINT, 'also_evaluated': ['argmax']}, evaluation_splits=['validation', 'test'],
            **LDA_CAT_PARAMS),
    ]


def stacking_experiments(dataset):
    notebook = 'catboost/v1/experiments_4.ipynb'
    topics = LDA_WINNER[dataset]
    linear_features, linear_model = finalist(dataset)
    stack = {
        'features': linear_features, 'model': linear_model, 'imbalance': 'none',
        'labels': [1, 2, 3, 4, 5], 'score': 'log_predict_proba_or_decision_function',
        'probability_floor': 1e-12, 'fit_scores': LINEAR_OOF, 'inference_scores': 'full_fit',
    }
    return [
        cat(dataset, code, notebook, note, lda_features(dataset, topics, **extra),
            weights='SqrtBalanced', decode='joint_shift', decode_params=JOINT,
            evaluation_splits=['test'], **LDA_CAT_PARAMS)
        for code, note, extra in (
            ('stk_ctl', 'Independently fitted no-stack CatBoost control', {}),
            ('stack', 'CatBoost with five Part A OOF scores', {'stack': stack}),
            ('stats', 'CatBoost with selected text statistics, without stacking', {'stats': STATS[dataset]}),
            ('stk_stats', 'CatBoost with OOF scores and selected text statistics',
             {'stack': stack, 'stats': STATS[dataset]}),
        )
    ] + [
        exp(dataset, 'lin_shift', notebook, 'linear', 'Part A control from raw scores on full fit',
            trained_on='fit', features=linear_features, model=linear_model, imbalance='none',
            decode='joint_shift', decode_params={
                **JOINT, 'score_type': 'log_predict_proba_or_decision_function',
            }, evaluation_splits=['test']),
    ]


def all_experiments(dataset=None):
    """Return one platform's recipes, or both as separate records."""
    if dataset is None:
        return all_experiments('wb') + all_experiments('amazon')
    if dataset not in DATASETS:
        raise ValueError(f'Unsupported Part B dataset: {dataset}')
    return (
        baseline_experiments(dataset) + chi2_experiments(dataset) + svd_experiments(dataset)
        + error_analysis_experiments(dataset) + lda_experiments(dataset) + stacking_experiments(dataset)
    )
