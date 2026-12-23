# Запуск тестов ML-сервиса

## Тесты ручек без PostgreSQL

Из каталога `ml_service/` установите зависимости API и тестов:

```bash
.venv/bin/python -m pip install -r service/requirements.txt
```

Затем запустите:

```bash
# Тесты одной ручки
.venv/bin/python -m pytest service/tests/test_info.py
.venv/bin/python -m pytest service/tests/test_health.py
.venv/bin/python -m pytest service/tests/test_experiment_detail.py
.venv/bin/python -m pytest service/tests/test_experiments.py
.venv/bin/python -m pytest service/tests/test_experiment_metrics.py
.venv/bin/python -m pytest service/tests/test_compare.py
.venv/bin/python -m pytest service/tests/test_auth_token.py
.venv/bin/python -m pytest service/tests/test_forward_parameters.py
.venv/bin/python -m pytest service/tests/test_forward.py

# Все быстрые тесты, в том числе выбор конфигураций экспортёра
.venv/bin/python -m pytest
```

Это единый шаблон для тестов API через FastAPI `TestClient`. По умолчанию `pytest` не запускает Docker и не требует PostgreSQL: в тестах ручек подменяем зависимость доступа к БД. Тестовые файлы добавляем вместе с соответствующими маршрутами.

Для ручной проверки `/info` из `ml_service/` запустите `.venv/bin/python -m uvicorn service.main:app --app-dir .. --reload`. В другом терминале выполните `curl http://127.0.0.1:8000/info` или откройте Swagger: <http://127.0.0.1:8000/docs>.

Для ручной проверки карточки нужна заполненная PostgreSQL (см. [инструкцию запуска](bd/README.md)). Запустите тот же локальный FastAPI и выполните:

```bash
curl 'http://127.0.0.1:8000/experiments/A1'
curl 'http://127.0.0.1:8000/experiments/f02_word12?by=origin_id&platform=wb'
curl 'http://127.0.0.1:8000/experiments?platform=wb&limit=5&offset=0'
curl 'http://127.0.0.1:8000/experiments/A2/metrics?split=validation'
curl 'http://127.0.0.1:8000/models/compare?left_experiment_id=A1&right_experiment_id=A2&split=validation'
```

Быстрые тесты `/auth/register` и `/auth/token` подменяют хранилище пользователей
и сами создают временные секреты. Для ручной проверки см. [AUTH.md](AUTH.md);
не используйте реальные пароли в тестовых файлах.

Там же проверяется защита `POST /experiments`, включая `401` и `403`, и автор новой записи.
Запуск воркера описан в [TRAINING.md](TRAINING.md).

Тесты `/forward` подменяют чтение каталога и модель. Для ручного вызова с реальной моделью сначала поднимите PostgreSQL, зарегистрируйте готовый `A2` через экспортёр (см. [utils/README.md](utils/README.md)) и установите ML-зависимости в окружение API:

```bash
.venv/bin/python -m pip install -r utils/requirements.txt
.venv/bin/python -m uvicorn service.main:app --app-dir .. --reload
```

```bash
curl -H 'Content-Type: application/json' \
  -d '{"experiment_id":"A2","text":"Товар пришёл вовремя, но упаковка была повреждена"}' \
  http://127.0.0.1:8000/forward
```

Если подготовленные модели лежат вне `ml_service/models/`, задайте `ML_MODEL_DIR` на корневой каталог с `part_a/`. Для проверки реального `A2.joblib` без запуска API и БД выполните **из корня репозитория** в ML-окружении:

```bash
ML_FORWARD_SMOKE=1 .venv/bin/python -m pytest -c ml_service/pyproject.toml \
  ml_service/utils/tests/test_part_a_inference.py -k real_a2
```

Проверки сохранения ML-преобразователей и декодеров требуют ML-зависимостей; без них эти тесты пропускаются. Если зависимости установлены в корневой `.venv`, выполните из корня репозитория без обучения на исходных данных:

```bash
.venv/bin/python -m pip install 'pytest>=8.3,<10'
.venv/bin/python -m pytest -c ml_service/pyproject.toml ml_service/utils/tests
```

Сбор реального артефакта на данных описан в [utils/README.md](utils/README.md).

## Проверки с PostgreSQL

Сейчас интеграционная проверка БД запускается отдельно. Из `ml_service/`:

```bash
bash bd/tests/test_init_database.sh
```

Она требует Docker Compose и поднимает временную PostgreSQL. `bd/tests/test_health_postgres.py` проверяет `/health` до миграций (`503`) и после них (`200`, ещё до загрузки записей). Затем скрипт сверяет выбранные для импорта строки с CSV. Интеграционные тесты сверяют с сохранёнными данными карточку по двум ID, страницы списка, метрики по выборкам и сравнение двух полных записей. Отдельно проверяем, что регистрация модели даёт `is_model_available=true` в карточке и повторный импорт не сбрасывает флаг. Все HTTP-проверки используют `TestClient` без подмены репозитория. При завершении временная БД удаляется; постоянная БД не затрагивается.

Идея общего запуска: `.venv/bin/python -m pytest --with-postgres`. Этот флаг пока не реализован; интеграционный тест запускайте через скрипт выше.

`test_training_postgres.py` проверяет параллельную выдачу ID, успешный и аварийный
дочерние процессы, метрики, веса в изолированном каталоге и доступ к созданному
эксперименту через API. Он не переобучает `A2` и не использует реальные датасеты.

`test_auth_users_postgres.py` проверяет регистрацию и вход с реальным хранилищем,
сохранение хеша и роли, параллельную вставку одного логина и импорт старых аккаунтов.
