from fastapi import APIRouter, HTTPException, status

from service.auth import (
    AuthUnavailable,
    auth_unavailable_response,
    hash_password,
    registration_access,
)
from service.db.auth import AuthUsersDependency
from service.db.dependencies import DatabaseUnavailable
from service.routes.auth_body import AuthBodyRoute
from service.schemas import ErrorResponse, RegisterRequest, RegisterResponse

router = APIRouter(tags=["Авторизация"], route_class=AuthBodyRoute)


@router.post(
    "/auth/register",
    status_code=status.HTTP_201_CREATED,
    response_model=RegisterResponse,
    summary="Зарегистрировать пользователя",
    description="Без кода создаёт аккаунт read, с правильным кодом — write.",
    responses={
        403: {"model": ErrorResponse, "description": "Неверный код регистрации"},
        409: {"model": ErrorResponse, "description": "Логин уже занят"},
        422: {"model": ErrorResponse, "description": "Недопустимый JSON или поля запроса"},
        503: {"model": ErrorResponse, "description": "Регистрация временно недоступна"},
    },
)
def post_auth_register(credentials: RegisterRequest, users: AuthUsersDependency) -> RegisterResponse:
    try:
        assess = registration_access(credentials.code)
        password_hash = hash_password(credentials.password)
        created = users.create(credentials.username, password_hash, assess)
    except (AuthUnavailable, DatabaseUnavailable) as error:
        raise auth_unavailable_response() from error
    if not created:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Логин уже занят")
    return RegisterResponse(username=credentials.username, assess=assess)
