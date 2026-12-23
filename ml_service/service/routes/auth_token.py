from fastapi import APIRouter, HTTPException, Response, status

from service.auth import AuthUnavailable, auth_unavailable_response, issue_token
from service.db.auth import AuthUsersDependency
from service.db.dependencies import DatabaseUnavailable
from service.routes.auth_body import AuthBodyRoute
from service.schemas import ErrorResponse, LoginRequest, TokenResponse

router = APIRouter(tags=["Авторизация"], route_class=AuthBodyRoute)


@router.post(
    "/auth/token",
    response_model=TokenResponse,
    summary="Получить токен",
    description="Проверяет логин и пароль и выдаёт JWT на 30 минут.",
    responses={
        401: {"model": ErrorResponse, "description": "Неверные учётные данные"},
        422: {"model": ErrorResponse, "description": "Недопустимый JSON или поля запроса"},
        503: {"model": ErrorResponse, "description": "Авторизация временно недоступна"},
    },
)
def post_auth_token(credentials: LoginRequest, response: Response, users: AuthUsersDependency) -> TokenResponse:
    try:
        token = issue_token(credentials, users.find(credentials.username))
    except (AuthUnavailable, DatabaseUnavailable) as error:
        raise auth_unavailable_response() from error
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
        )

    response.headers["Cache-Control"] = "no-store"
    return token
