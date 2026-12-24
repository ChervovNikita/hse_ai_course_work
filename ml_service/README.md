# ML Service — чекпойнт 4

**Трек:** исследовательский проект, PRO («Инструменты разработки»).

[Задание](https://docs.google.com/document/d/1xAoTVa6h70qxN3r0BBO4HL7Hd_L1iQ8b2Rxg8UFixYs/edit?tab=t.0) · [Результаты Part B](../experiments/part_b/README.md)

Сервис показывает результаты исследования по предсказанию оценок отзывов
Wildberries и Amazon. Он умеет сравнивать эксперименты, предсказывать оценку
готовой моделью и запускать обучение по шаблону.

Для локального запуска и проверок используйте единый [`requirements.txt`](requirements.txt)
в окружении `ml_service/.venv` (Python 3.14). Команды установки и проверок — в [TESTING.md](TESTING.md).

## Запуск в Docker

Все команды ниже выполняются **из корня репозитория**. Нужен Docker с Compose v2.
При отсутствии локальных секретов создайте их вне репозитория. Пример для локального
Linux с обычным Docker Engine: `ML_UID` и `ML_GID` задают непривилегированного
пользователя контейнера, который сможет прочитать созданные вами файлы `0600`.

```bash
export ML_UID="$(id -u)" ML_GID="$(id -g)"
python3 - <<'PY'
import os
from pathlib import Path
from secrets import token_urlsafe

os.umask(0o077)
directory = Path.home() / ".config" / "hse-ml-service"
directory.mkdir(parents=True, exist_ok=True)
for name in ("postgres_password", "jwt_secret", "register_write_code"):
    path = directory / name
    if not path.exists():
        with path.open("x", encoding="utf-8") as file:
            file.write(token_urlsafe(32) + "\n")
PY
mkdir -p ml_service/models
docker compose up --build --wait --wait-timeout 120
```

Для серверного развёртывания UID/GID по умолчанию — `10001`. Дайте этому
пользователю доступ на чтение смонтированных секретов и моделей, а для профиля
`training` — ещё и на запись в каталог моделей. Bind-mounted Docker secrets
используют права исходных файлов. Не делайте секреты общедоступными. Другие пути
можно задать через `POSTGRES_PASSWORD_FILE`, `ML_JWT_SECRET_FILE` и
`ML_REGISTER_WRITE_CODE_FILE`. Значения секретов не передаются в образ и не попадают в Git.

Compose запускает PostgreSQL, ждёт готовности, а затем сервис `init` применяет
миграции Alembic и импортирует опубликованный каталог. После этого запускается API.
PostgreSQL не публикуется на хосте; её данные сохраняются в именованном томе.
Этот Compose не заменяет прежний локальный запуск только PostgreSQL из `bd/`.

- Swagger: <http://127.0.0.1:8000/docs>
- Готовность: `curl -fsS http://127.0.0.1:8000/health`
- Каталог: `curl -fsS 'http://127.0.0.1:8000/experiments?limit=2'`

Порт `8000` можно поменять через `ML_API_PORT`. Для доступа по сети поставьте
перед API обратный прокси с HTTPS; обычный Compose публикует порт только на loopback.

## Проверить `/forward` на готовом `A2`

Поместите заранее экспортированный доверенный `A2.joblib` в
`ml_service/models/part_a/`. Если готового файла нет, его один раз собирают вне
контейнера по [инструкции экспортёра](utils/README.md), а не при старте API.
Можно переопределить корневую папку моделей через `ML_MODEL_DIR` до запуска Compose.
API монтирует её только для чтения.

Зарегистрируйте файл и выполните запрос:

```bash
docker compose exec -T api python -m bd.model_availability A2 /app/ml_service/models/part_a/A2.joblib
curl -fsS http://127.0.0.1:8000/forward \
  -H 'Content-Type: application/json' \
  -d '{"experiment_id":"A2","text":"Товар понравился, но упаковка помята"}'
```

## Регистрация с правом `write` и обучение

Базовый Compose разрешает регистрацию без кода с правом `read`. Чтобы разрешить
передачу кода `write`, подключите дополнение `compose.write.yaml`. Чтобы сразу
включить воркер, из корня выполните:

```bash
docker compose -f compose.yaml -f compose.write.yaml --profile training up --build --wait
```

Воркер читает `wb_reviews.csv.gz` и `amazon_reviews.csv.gz` из `ML_DATA_DIR`
(по умолчанию `./data`). Датасеты монтируются только в воркер и только для чтения;
он использует Python из образа, а не `.venv` хоста. Веса он пишет в общий
каталог моделей. Как получить токен и запустить эксперимент через Swagger,
описано в [AUTH.md](AUTH.md) и [TRAINING.md](TRAINING.md).

Для остановки используйте `docker compose stop` или ту же команду с `-f` и
профилем, с которыми запускали сервис. Без флага `--volumes` именованный том
PostgreSQL сохраняется.
