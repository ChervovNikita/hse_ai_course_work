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

# Тесты всех ручек и правил сравнения
.venv/bin/python -m pytest
```

Это единый шаблон для тестов API через FastAPI `TestClient`. По умолчанию `pytest` не запускает Docker и не требует PostgreSQL: в тестах ручек подменяем зависимость доступа к БД. Тестовые файлы добавляем вместе с соответствующими маршрутами.

Для ручной проверки `/info` из `ml_service/` запустите `.venv/bin/python -m uvicorn service.main:app --reload`. В другом терминале выполните `curl http://127.0.0.1:8000/info` или откройте Swagger: <http://127.0.0.1:8000/docs>.

Для ручной проверки карточки нужна заполненная PostgreSQL (см. [инструкцию запуска](bd/README.md)). Запустите тот же локальный FastAPI и выполните:

```bash
curl 'http://127.0.0.1:8000/experiments/A1'
curl 'http://127.0.0.1:8000/experiments/f02_word12?by=origin_id&platform=wb'
curl 'http://127.0.0.1:8000/experiments?platform=wb&limit=5&offset=0'
curl 'http://127.0.0.1:8000/experiments/A2/metrics?split=validation'
curl 'http://127.0.0.1:8000/models/compare?left_experiment_id=A1&right_experiment_id=A2&split=validation'
```

Тесты `/auth/token` сами создают временную конфигурацию и ключ. Для ручной проверки см. [AUTH.md](AUTH.md); не используйте реальные пароли в тестовых файлах.

`test_forward_parameters.py` проверяет подготовленную валидацию дополнительных входов. HTTP-маршрут `/forward` пока не подключён.

## Проверки с PostgreSQL

Сейчас интеграционная проверка БД запускается отдельно. Из `ml_service/`:

```bash
bash bd/tests/test_init_database.sh
```

Она требует Docker Compose и поднимает временную PostgreSQL. `bd/tests/test_health_postgres.py` проверяет `/health` до миграций (`503`) и после них (`200`, ещё до загрузки записей). Затем скрипт сверяет выбранные для импорта строки с CSV. Интеграционные тесты сверяют с сохранёнными данными карточку по двум ID, страницы списка, метрики по выборкам и сравнение двух полных записей. Все HTTP-проверки используют `TestClient` без подмены репозитория. При завершении временная БД удаляется; постоянная БД не затрагивается.

Идея общего запуска: `.venv/bin/python -m pytest --with-postgres`. Этот флаг пока не реализован; интеграционный тест запускайте через скрипт выше.
