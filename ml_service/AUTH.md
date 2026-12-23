# Вход и JWT

Для локальной разработки на `127.0.0.1` достаточно следующих шагов. При доступе по сети используйте HTTPS для входа и защищённых запросов. PostgreSQL для самой выдачи токена не нужна.

## Подготовить учётные записи

Установите зависимости по [TESTING.md](TESTING.md). Затем из `ml_service/` один раз создайте локальные файлы. Команда спрашивает пароли скрыто, сохраняет только хэши и не перезаписывает существующие файлы.

```bash
.venv/bin/python - <<'PY'
import json
import os
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path
from secrets import token_urlsafe
from argon2 import PasswordHasher

os.umask(0o077)
directory = Path.home() / ".config" / "hse-ml-service"
users_file = directory / "auth_users.json"
key_file = directory / "jwt_secret"
if users_file.exists() or key_file.exists():
    raise SystemExit("Файлы уже существуют. Не перезаписываю.")
directory.mkdir(parents=True, exist_ok=True)
hasher = PasswordHasher()
users = {}
for username in ("reader", "writer"):
    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        password = getpass(f"Пароль для {username}: ")
    if not password or len(password) > 256:
        raise SystemExit("Пароль должен содержать от 1 до 256 символов")
    users[username] = {"password_hash": hasher.hash(password), "can_write_notes": username == "writer"}
with users_file.open("x", encoding="utf-8") as file:
    json.dump(users, file)
with key_file.open("x", encoding="utf-8") as file:
    file.write(token_urlsafe(32) + "\n")
PY
```

Укажите пути и запустите API:

```bash
export ML_AUTH_USERS_FILE="$HOME/.config/hse-ml-service/auth_users.json"
export ML_JWT_SECRET_FILE="$HOME/.config/hse-ml-service/jwt_secret"
.venv/bin/python -m uvicorn service.main:app --app-dir .. --reload
```

## Получить и использовать токен

В [Swagger](http://127.0.0.1:8000/docs) откройте `POST /auth/token` и передайте JSON с `username` и `password`. Ответ содержит `access_token`, `token_type: "bearer"` и `expires_in: 1800`. Не копируйте пароль или токен в URL, логи и историю команд.

Когда подключим защищённую запись заметок, вставьте выданный `access_token` в **Authorize**. Клиент отправит `Authorization: Bearer <токен>`. Без действительного токена будет `401`, с токеном читателя — `403`. Публичные GET-ручки токен не требуют.

JWT не хранится в PostgreSQL. Права фиксируются на срок действия токена; отдельного досрочного отзыва и refresh-токенов пока нет.
