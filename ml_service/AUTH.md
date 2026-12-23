# Регистрация, вход и JWT

Подготовьте PostgreSQL по [инструкции БД](bd/README.md): API использует таблицу
`auth_users` из миграции `0006`. В ней хранятся логин, Argon2id-хеш со случайной
солью и право `assess` (`read` или `write`). Открытых паролей в БД нет. Отдельный
файл для соли не нужен.

## Секреты

Нужны два независимых секрета: ключ JWT и, если нужна регистрация с правом `write`,
код приглашения. Для локальной разработки сгенерируйте их из `ml_service/` без
вывода значений в терминал. `open("x")` не перезаписывает существующие файлы:

```bash
.venv/bin/python - <<'PY'
import os
from pathlib import Path
from secrets import token_urlsafe

os.umask(0o077)
directory = Path.home() / ".config" / "hse-ml-service"
directory.mkdir(parents=True, exist_ok=True)
for name in ("jwt_secret", "register_write_code"):
    path = directory / name
    if not path.exists():
        with path.open("x", encoding="utf-8") as file:
            file.write(token_urlsafe(32) + "\n")
PY
export ML_JWT_SECRET_FILE="$HOME/.config/hse-ml-service/jwt_secret"
export ML_REGISTER_WRITE_CODE_FILE="$HOME/.config/hse-ml-service/register_write_code"
.venv/bin/python -m uvicorn service.main:app --app-dir .. --reload
```

Для контейнера подключите серверные файлы вне Git как Docker secrets. Пример
дополнения к Compose-конфигурации API:

```yaml
services:
  api:
    environment:
      ML_JWT_SECRET_FILE: /run/secrets/jwt_secret
      ML_REGISTER_WRITE_CODE_FILE: /run/secrets/register_write_code
    secrets:
      - jwt_secret
      - register_write_code
secrets:
  jwt_secret:
    file: /srv/ml-service/secrets/jwt_secret
  register_write_code:
    file: /srv/ml-service/secrets/register_write_code
```

Дайте пользователю контейнера чтение этих файлов, не делая их общедоступными.
На прокси используйте HTTPS для запросов по сети, ограничивайте размер тела и
частоту запросов к `/auth/register` и `/auth/token`, не логируйте тело запросов
и заголовок `Authorization`. Не вставляйте секреты в URL или историю команд.

## Зарегистрироваться и войти

В Swagger (`/docs`) откройте `POST /auth/register`. Введите `username`,
`password` (12–256 символов) и, если получили приглашение, `code`.

| Запрос | Результат |
|---|---|
| Без кода | `201`, `assess=read` |
| С правильным кодом | `201`, `assess=write` |
| С неверным кодом | `403`, аккаунт не создаётся |
| С кодом, но файл на сервере не настроен или недоступен | `503`, аккаунт не создаётся |
| Логин уже занят | `409` |

`POST /auth/token` принимает `username` и `password`. Вставьте `access_token`
из ответа в **Authorize**, чтобы вызвать защищённый `POST /experiments`. Без
действительного токена будет `401`, с `assess=read` — `403`. Публичные GET и
`/forward` токен не требуют.

Права в JWT действуют до истечения токена (30 минут); refresh и досрочный отзыв
не реализованы. Замена кода не отзывает уже выданное право `write`.

## Перенести прежние аккаунты

После миграции из `ml_service/` передайте путь к доверенному старому файлу
аккаунтов. Команда переносит Argon2id-хеши, сопоставляет `can_write_notes=true`
с `write` и не перезаписывает существующие логины:

```bash
.venv/bin/python -m bd.import_auth_users /absolute/path/to/auth_users.json
```

После перехода старые JWT недействительны: войдите снова. Старый файл API не читает.
