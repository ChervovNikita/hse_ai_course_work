# Развёртывание API и PostgreSQL

Выберите режим: **весь стек в Docker** — основной путь для знакомства с сервисом;
**только PostgreSQL в Docker** — вариант для разработки с локальным Python.
Все команды выполняются **из корня репозитория**, если не указан другой каталог.

## Весь стек в Docker

Нужны Docker с Compose v2 и доступом к Docker Engine, Python 3 для подготовки
секретов и `curl` для проверки. Для старта каталога датасеты и файлы моделей не нужны.
Проверьте `docker info` и `docker compose version` перед запуском. В WSL
используйте Docker Engine или Docker Desktop с включённой интеграцией для вашего
дистрибутива: команды рассчитаны на Linux-пути и права доступа к файлам.

### 1. Подготовить секреты и каталог моделей

На Linux и в WSL с обычным Docker Engine выполните от непривилегированного пользователя:

```bash
export ML_UID="$(id -u)" ML_GID="$(id -g)"
python3 ml_service/utils/prepare_secrets.py
mkdir -p ml_service/models
```

Скрипт создаёт `postgres_password` и `jwt_secret` в `~/.config/hse-ml-service/`
с правами `0600`. Он выводит только пути и не перезаписывает существующие файлы.
`ML_UID` и `ML_GID` задают пользователя контейнера: он должен читать секреты
и модели. Если `ML_MODEL_DIR` задан, заранее создайте каталог по этому пути
вместо `ml_service/models`. Для серверного запуска с UID/GID по умолчанию (`10001`)
выдайте права этому пользователю, не открывая секреты всем.

Файлы можно переопределить абсолютными путями через `POSTGRES_PASSWORD_FILE`
и `ML_JWT_SECRET_FILE`. Для существующего тома PostgreSQL нужен **прежний** пароль:
если файл утрачен, но значение известно, скрипт может запросить его без отображения
через `--prompt-postgres-password`. Генерация нового файла не меняет пароль в старом томе.

### 2. Запустить и проверить

```bash
docker compose up --build --wait --wait-timeout 120
docker compose ps -a
curl -fsS http://127.0.0.1:8000/health
curl -fsS 'http://127.0.0.1:8000/experiments?limit=2'
```

Compose запускает PostgreSQL (`db`), ждёт готовности, затем `init` выполняет
`alembic upgrade head` и импорт каталога. Для `init` завершение с кодом `0` —
нормальный результат. Только затем стартует `api`. PostgreSQL не публикуется на
хосте и хранит данные в именованном томе. У API по умолчанию порт `8000` на
`127.0.0.1`; порт можно изменить через `ML_API_PORT`.

Откройте [Swagger](http://127.0.0.1:8000/docs). Если каталог не отвечает, проверьте
`docker compose logs db init api`. Эндпоинт `/info` не обращается к PostgreSQL;
для проверки её доступности и схемы используйте `/health`.

### 3. При необходимости подключить модель и обучение

Проверим `/forward` на примере `A2`: положите доверенный `A2.joblib` в
`ml_service/models/part_a/` (или в `part_a/` внутри каталога `ML_MODEL_DIR`).
Если файла нет, [экспортируйте его отдельно](utils/README.md#экспорт-моделей-part-a):
API не обучает модели при старте или запросе. Смонтированный каталог доступен API
только на чтение. Зарегистрируйте файл и отправьте пример отзыва:

```bash
docker compose exec -T api python -m bd.model_availability A2 /app/ml_service/models/part_a/A2.joblib
curl -fsS http://127.0.0.1:8000/forward \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"A2","text":"Товар понравился, но упаковка помята"}'
```

#### Как добавить `A1` и `A3`

Кроме `A2`, можно подключить модели `A1` и `A3`. Все три эксперимента относятся
к Wildberries.

Если доверенные `A1.joblib` и `A3.joblib` уже есть, положите их рядом с `A2.joblib`.
Иначе [подготовьте окружение экспортёра](utils/README.md#экспорт-моделей-part-a)
и выполните из корня репозитория:

```bash
output="$(mktemp -d)"
ml_service/.venv/bin/python -m ml_service.utils.export_part_a --id A1 --id A3 --output-dir "$output"
model_dir="${ML_MODEL_DIR:-./ml_service/models}/part_a"
mkdir -p "$model_dir"
cp -i "$output/A1.joblib" "$output/A3.joblib" "$model_dir/"
```

Зарегистрируйте оба артефакта в запущенном API:

```bash
for id in A1 A3; do
  docker compose exec -T api python -m bd.model_availability \
    "$id" "/app/ml_service/models/part_a/$id.joblib"
done
```

Теперь можно подставить `A1`, `A2` или `A3` в `experiment_id` в примере
`/forward` выше, оставив текст отзыва одинаковым.

#### Как добавить модели Part B

Записи `B1`–`B46` импортируются при инициализации каталога. Обучение и
регистрация готового файла описаны в [инструкции Part B](utils/README.md#импорт-и-экспорт-part-b).

#### Как включить обучение

Базовый Compose позволяет зарегистрироваться с правом `read`, но не запускает
воркер. Для регистрации с правом `write` и обработки заданий:

```bash
python3 ml_service/utils/prepare_secrets.py --with-write
docker compose -f compose.yaml -f compose.write.yaml --profile training up --build --wait
```

Код приглашения хранится в `register_write_code` или в файле
`ML_REGISTER_WRITE_CODE_FILE`. Не публикуйте его. Воркер читает
`wb_reviews.csv.gz` и `amazon_reviews.csv.gz` из `ML_DATA_DIR` (по умолчанию `./data`)
и должен иметь право записи в каталог моделей. Как получить JWT и поставить
задание — в [AUTH.md](AUTH.md) и [TRAINING.md](TRAINING.md).

### 4. Остановить или открыть доступ по сети

Для остановки используйте `docker compose stop`. Если запускали с дополнением
и профилем, передайте те же `-f` и `--profile training`. Не удаляйте том с
PostgreSQL, если нужны сохранённые эксперименты и аккаунты.

Для сетевого доступа оставьте API на loopback и поставьте перед ним обратный
прокси с HTTPS, лимитами размеров и частоты запросов. Не логируйте тела запросов
авторизации и заголовки `Authorization`. Не публикуйте порт PostgreSQL и не
выдавайте код `write` посетителям демо.

## Только PostgreSQL в Docker, API локально

Нужны Docker Compose v2 и Python 3.14. Этот режим использует отдельный
[`bd/compose.yaml`](bd/compose.yaml); по умолчанию PostgreSQL слушает
`127.0.0.1:5433`, пользователь и база — `ml_service`.

```bash
python3.14 -m venv ml_service/.venv
ml_service/.venv/bin/python -m pip install -r ml_service/requirements.txt
python3 ml_service/utils/prepare_secrets.py
bash ml_service/utils/init_database.sh
```

Скрипт запускает `docker compose -f bd/compose.yaml up` **из `ml_service/`**,
дожидается готовности БД, применяет Alembic и импортирует каталог экспериментов. Его можно
запускать повторно; [как обновляются записи](bd/README.md#источник-и-повторный-импорт)
описано отдельно. Если API не нужен, `prepare_secrets.py --postgres-only` создаст
только пароль PostgreSQL.

Затем запустите API в том же терминале:

```bash
export ML_JWT_SECRET_FILE="${ML_JWT_SECRET_FILE:-$HOME/.config/hse-ml-service/jwt_secret}"
cd ml_service
.venv/bin/python -m uvicorn service.main:app --app-dir .. --reload
```

Для локальной регистрации с кодом `write` создайте его через
`prepare_secrets.py --with-write` и экспортируйте `ML_REGISTER_WRITE_CODE_FILE`
перед запуском API. Для обучения используйте [отдельный воркер](TRAINING.md).
При нестандартных настройках передавайте одни и те же переменные подключения
скрипту, API и воркеру. Примеры — в [`.env.example`](.env.example): локальный Python
не читает этот файл автоматически.

Для остановки только БД выполните **из корня репозитория**:

```bash
docker compose -f ml_service/bd/compose.yaml stop
```
