# CatBoost Part B — v1

Таблицы и графики сохранены **внутри** ноутбуков. Чтобы посмотреть результаты,
переобучать модели не нужно.

| Ноутбук | Содержание |
|---|---|
| [`experiments_0.ipynb`](experiments_0.ipynb) | TF-IDF и χ²; веса `Balanced` и `SqrtBalanced`; признаки редких классов и сдвиги скоров. |
| [`experiments_1.ipynb`](experiments_1.ipynb) | Диагностика, подбор и тестовая оценка SVD. |
| [`experiments_2.ipynb`](experiments_2.ipynb) | Примеры ошибок CatBoost на валидации. |
| [`experiments_3.ipynb`](experiments_3.ipynb) | LDA: подбор числа тем и сравнение со сдвигами и без. |
| [`experiments_4.ipynb`](experiments_4.ipynb) | Стекинг с групповыми OOF-скорами Part A и отдельный прогон с отобранными текстовыми статистиками. |
| [`text_statistics.ipynb`](text_statistics.ipynb) | Отдельный анализ корреляций текстовых признаков с оценками. |

## Повторный запуск

Из корня репозитория в виртуальном окружении на Python 3.14.4:

```bash
python -m pip install -r experiments/part_b/catboost/v1/requirements.txt
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3 (CatBoost v1)"
mkdir -p data/splits/catboost_v1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  jupyter execute --timeout=-1 --kernel_name=python3 \
  --output="$PWD/data/splits/catboost_v1/{notebook_name}.executed.ipynb" \
  experiments/part_b/catboost/v1/experiments_4.ipynb
```

Для другого эксперимента замените имя входного ноутбука. Команда сохраняет
исполненную копию в игнорируемой папке `data/splits/` и не перезаписывает
ноутбук с сохранёнными результатами. Отдельные секции можно запускать в
Jupyter с их первой ячейки настройки. Обучение на полном наборе может
занять значительное время.

- Данные загружаются из версионируемых `data/{wb,amazon}_reviews.csv.gz`.
  Разбиения по товарам строятся через [`ml/prepare_splits.py`](../../../../ml/prepare_splits.py);
  предварительно сохранять CSV сплитов не нужно.
- Общие модули: [`../experiment_0.py`](../experiment_0.py),
  [`../score_stacking.py`](../score_stacking.py) и [`protocol.py`](protocol.py).
  Конфигурации линейных контролей берутся из
  [`Part A/results_final.csv`](../../../part_a/results_final.csv).
- `experiments_1` использует сохранённые линейные контроли из `experiments_0`.
  Для свежего полного прогона `experiments_1` оставьте `SVD_RUN_DIR` незаданной.
  Если для анализа сдвига в `experiments_0` нужны локальные `.cbm`, сначала
  выполните секцию построения матриц ошибок `Balanced`: она их пересоздаёт.
  Локальный `baseline.joblib` не обязателен: без него линейный контроль
  переобучается.
