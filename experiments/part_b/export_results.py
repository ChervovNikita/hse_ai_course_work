"""Export saved Part B notebook evaluations without running any notebook.

Run from the repository root: python -m experiments.part_b.export_results
"""

import csv
import json
import re
from functools import cache
from pathlib import Path
from xml.etree import ElementTree

from .experiments import DATASETS, all_experiments

ROOT = Path(__file__).resolve().parent
METRICS = ('macro_f1', 'mae', 'accuracy')
CLASS_METRICS = ('f1', 'mae', 'precision', 'recall')
FIELDS = (
    'dataset', 'group', 'exp_id', 'trained_on', 'split', 'decode', 'n_eval',
    *METRICS, *(f'{metric}_{rating}' for metric in CLASS_METRICS for rating in range(1, 6)),
    'notebook', 'cells',
)


@cache
def outputs(number, cell_id):
    notebook = ('experiments_baseline.ipynb' if number == -1
                else f'catboost/v1/experiments_{number}.ipynb')
    cells = json.loads((ROOT / notebook).read_text(encoding='utf-8'))['cells']
    cell, = (cell for cell in cells if cell['id'] == cell_id)
    return [output.get('data', {}) for output in cell.get('outputs', [])]


def table(number, cell_id, index=0, columns=None):
    html = [''.join(data.get('text/html', '')) for data in outputs(number, cell_id)]
    html = [value for value in html if '<table' in value][index]
    root = ElementTree.fromstring(html[html.index('<table'):html.index('</table>') + len('</table>')])
    if columns is None:
        columns = [cell.text or '_' for cell in root.find('thead/tr')]
    rows, spans = [], {}
    for row in root.findall('tbody/tr'):
        values = []
        cells = iter(row)
        for i in range(len(columns)):
            if i in spans:
                text, remaining = spans.pop(i)
                if remaining > 1:
                    spans[i] = text, remaining - 1
            else:
                cell = next(cells)
                text = ''.join(cell.itertext()).strip()
                count = int(cell.get('rowspan', 1))
                if count > 1:
                    spans[i] = text, count - 1
            values.append(text)
        if next(cells, None) is not None:
            raise ValueError(f'Unexpected table width in {cell_id}')
        rows.append(dict(zip(columns, values)))
    return rows


def one(rows, **conditions):
    row, = (row for row in rows if all(row.get(key) == value for key, value in conditions.items()))
    return row


def per_class(rows, **columns):
    """Flatten selected per-rating metrics into the same row as aggregate metrics."""
    if not rows:
        return {}
    if sorted(int(row['rating']) for row in rows) != list(range(1, 6)):
        raise ValueError('Expected exactly one row for each of the five ratings')
    return {
        f'{metric}_{row["rating"]}': row[column]
        for row in rows for metric, column in columns.items()
    }


def selected(rows, column, value, **extra):
    return [row for row in rows if row[column] == value
            and all(row.get(key) == expected for key, expected in extra.items())]


def diagnostic_accuracy(dataset):
    """The notebook prints complete category counts, not just sampled examples."""
    platform = None
    counts = []
    for output in outputs(2, 'show-examples'):
        text = ''.join(output.get('text/markdown', '')).strip()
        if text in ('## WB', '## AMAZON'):
            platform = text[3:].lower()
        if platform == dataset:
            match = re.fullmatch(r'\*\*(.+):\*\* показываем \d+ из ([\d,]+)\.', text)
            if match:
                label, count = match.groups()
                counts.append((label, int(count.replace(',', ''))))
    total = sum(count for _, count in counts)
    expected = {'wb': 50_138, 'amazon': 46_766}[dataset]
    if total != expected:
        raise ValueError(f'{dataset}: incomplete validation counts')
    correct = sum(count for label, count in counts if label == 'Предсказано правильно')
    return {'n': total, 'accuracy': correct / total}


def collect(dataset):
    configs = {row['exp_id']: row for row in all_experiments(dataset)}
    suffix = 'wb' if dataset == 'wb' else 'am'
    current, historical = [], []

    def add(code, split, number, cell, row, *, decode=None, old=False, cells=(), **extra):
        if split not in ('validation', 'test'):
            raise ValueError(f'Unexpected evaluation split: {split}')
        exp_id = f'{code}_{suffix}'
        config = configs.get(exp_id)
        if old == (config is not None):
            raise ValueError(f'Unexpected experiment membership: {exp_id}')
        row = {**row, **extra}
        (historical if old else current).append({
            'dataset': dataset,
            'group': config['group'] if config else ('linear' if code.startswith(('lr_', 'lin_')) else 'catboost'),
            'exp_id': exp_id,
            'trained_on': 'train' if old else config['trained_on'],
            'split': split,
            'decode': decode or (config['decode'] if config else 'argmax'),
            'n_eval': row.get('n', ''),
            **{metric: row[metric] for metric in FIELDS[7:-2] if metric in row},
            'notebook': ('experiments_baseline.ipynb' if number == -1
                         else f'catboost/v1/experiments_{number}.ipynb'),
            'cells': ';'.join((cell, *cells)),
        })

    cell = 'fit-baseline'
    base = table(-1, cell, columns=('dataset', 'part', *METRICS, *(f'f1_{i}' for i in range(1, 6)),
                                    'n_features', 'fit_sec'))
    add('lr_fit', 'validation', -1, cell, one(base, dataset=dataset, part='validation'))
    add('lr_train', 'test', -1, cell, one(base, dataset=dataset, part='test'), old=True)

    cell = 'validation-winners'
    winner = one(table(0, cell, columns=('scope', 'n_features', 'trees', 'macro_f1', 'mae')), scope=dataset)
    add(f'chi{winner["n_features"]}', 'validation', 0, cell, winner)

    cell = 'overall-test-results'
    classes = 'test-results-by-class'
    for code, model, decode in (
        ('chi_train', f'catboost_{dataset}', 'argmax'), ('lin_train', f'best_a_{dataset}', 'bias'),
    ):
        add(code, 'test', 0, cell, one(table(0, cell), test=dataset, model=model),
            old=True, decode=decode, cells=(classes,),
            **per_class(selected(table(0, classes), 'test', dataset, model=model), f1='f1', mae='mae'))

    cell = 'balanced-test-tables'
    cat_model = f'catboost_{dataset}'
    row = one(table(0, cell), test=dataset, model=cat_model)
    add('bal_train', 'test', 0, cell, row, old=True, macro_f1=row['macro_f1_balanced'], mae=row['mae_balanced'],
        **per_class(selected(table(0, cell, 1), 'test', dataset, model=cat_model),
                    f1='f1_balanced', mae='mae_balanced'))

    cell = 'balanced-select-five-star-shift'
    row = one(table(0, cell), Выборка=dataset)
    for decode, variant, label in (('argmax', 'без сдвига', 'Без сдвига'), ('shift_5', 'со сдвигом', 'Со сдвигом')):
        add('bal_art', 'validation', 0, cell, {}, decode=decode,
            macro_f1=row[f'Macro-F1 {variant}'], mae=row[f'MAE {variant}'])
        test = 'balanced-five-star-shift-test'
        classes = 'balanced-five-star-shift-by-rating'
        score = one(table(0, test), Тест=dataset, Вариант=label)
        class_rows = table(0, classes, DATASETS.index(dataset),
                           ('rating', 'f1_argmax', 'mae_argmax', 'f1_shift_5', 'mae_shift_5'))
        add('bal_art', 'test', 0, test, {}, decode=decode, cells=(classes,),
            macro_f1=score['Macro-F1'], mae=score['MAE'],
            **per_class(class_rows, f1=f'f1_{decode}', mae=f'mae_{decode}'))

    cell = 'rare-class-catboost-test'
    classes = 'rare-class-catboost-plot'
    add('rare', 'test', 0, cell, one(table(0, cell, 1), test=dataset, model='Balanced + признаки 2–4★'),
        cells=(classes,), **per_class(
            [{'rating': row['Истинная оценка'], **row} for row in selected(table(0, classes), 'Площадка', dataset)],
            f1='F1 с доп. признаками', mae='MAE с доп. признаками',
        ))

    cell = 'sqrt-balanced-results'
    row = one(table(0, cell), test=dataset, control=f'{cat_model} (Balanced)')
    add('sqrt_train', 'test', 0, cell, row, old=True, macro_f1=row['macro_f1_sqrt'], mae=row['mae_sqrt'],
        **per_class(selected(table(0, cell, 1), 'test', dataset), f1='f1_sqrt', mae='mae_sqrt'))

    cell = 'joint-offsets-results'
    add('lin_fit', 'test', 0, cell, one(table(0, cell), test=dataset, model='Финалист Part A (macro-F1)'))
    # This control uses the same fit-only recipe as the reproduced baseline.
    add('lr_fit', 'test', 0, cell, one(table(0, cell), test=dataset, model='Линейный бейзлайн'))
    for decode, label, column in (('argmax', 'без сдвигов', 'plain'), ('joint_shift', 'со сдвигами', 'shifted')):
        add('sqrt_fit', 'test', 0, cell, one(table(0, cell), test=dataset, model=f'SqrtBalanced {label}'),
            decode=decode, **per_class(selected(table(0, cell, 1), 'test', dataset),
                                       f1=f'f1_{column}', mae=f'mae_{column}'))

    cell = f'svd-validation-{dataset}'
    for row in table(1, cell):
        code = f'svd{row["n_svd"]}'
        add(code, 'validation', 1, cell, row, decode='argmax')
        add(code, 'validation', 1, cell, row, macro_f1=row['macro_f1_shift'], mae=row['mae_shift'])
    cell = 'svd-test-tables'
    add('svd_train', 'test', 1, cell, one(table(1, cell), test=dataset, model='CatBoost: SVD + χ²'),
        old=True, decode='shift_5', **per_class(selected(table(1, cell, 1), 'test', dataset), f1='f1', mae='mae'))

    add('bal_diag', 'validation', 2, 'show-examples', diagnostic_accuracy(dataset))

    cell = 'lda-search'
    for row in selected(table(3, cell), 'platform', dataset):
        add(f'lda{row["n_topics"]}', 'validation', 3, cell, row)
    cell = 'lda-final-results'
    add('lda0_train', 'test', 3, cell, one(table(3, cell), platform=dataset, model='CatBoost + SVD'), old=True)
    add('lda_train', 'test', 3, cell, one(table(3, cell), platform=dataset, model='CatBoost + SVD + LDA'),
        old=True, **per_class(selected(table(3, cell, 2), 'platform', dataset),
                              f1='f1', mae='mae', precision='precision', recall='recall'))
    for decode, label, column in (('argmax', 'без сдвигов', 'plain'), ('joint_shift', 'со сдвигами', 'shifted')):
        model = f'CatBoost + SVD + LDA, {label}'
        cell = 'lda-sqrt-shift-chosen'
        add('lda_shift', 'validation', 3, cell, one(table(3, cell), platform=dataset, model=model), decode=decode)
        cell = 'lda-sqrt-shift-results'
        add('lda_shift', 'test', 3, cell, one(table(3, cell), test=dataset, model=model),
            decode=decode, **per_class(selected(table(3, cell, 1), 'test', dataset),
                                       f1=f'f1_{column}', mae=f'mae_{column}'))

    cell = 'part-a-stacking-results'
    for code, model in (
        ('stk_ctl', 'CatBoost без скоров Part A'), ('stack', 'CatBoost + 5 скоров Part A'),
        ('lin_shift', 'Финалист Part A'),
    ):
        add(code, 'test', 4, cell, one(table(4, cell), platform=dataset, model=model),
            **per_class(selected(table(4, cell, 1), 'platform', dataset), f1=model))
    cell = 'text-statistics-results'
    pivot_columns = ('platform', 'rating', 'n', 'cat_f1', 'lr_f1', 'lin_f1', 'cat_mae', 'lr_mae', 'lin_mae')
    add('stats', 'test', 4, cell, one(table(4, cell), platform=dataset, model='CatBoost + текстовые статистики'),
        **per_class(selected(table(4, cell, 2, pivot_columns), 'platform', dataset), f1='cat_f1', mae='cat_mae'))
    cell = 'stacking-stats-results'
    add('stk_stats', 'test', 4, cell,
        one(table(4, cell), platform=dataset, model='CatBoost: стекинг + статистики', train_partition='fit'),
        **per_class(selected(table(4, cell, 1), 'platform', dataset), f1='f1', mae='mae',
                    precision='precision', recall='recall'))
    return current, historical


def write(path, rows):
    seen = set()
    for row in rows:
        key = tuple(row[field] for field in ('exp_id', 'split', 'decode'))
        if key in seen:
            raise ValueError(f'Duplicate evaluation: {key}')
        seen.add(key)
        if not any(row.get(metric) for metric in METRICS):
            raise ValueError(f'No aggregate metric: {key}')
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    current, historical = zip(*(collect(dataset) for dataset in DATASETS), strict=True)
    write(ROOT / 'results.csv', [row for group in current for row in group])
    write(ROOT / 'results_historical.csv', [row for group in historical for row in group])


if __name__ == '__main__':
    main()
