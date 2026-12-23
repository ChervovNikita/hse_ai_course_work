from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException

from service.auth import AuthUnavailable, auth_unavailable_response, issue_token
from service.schemas import ErrorResponse, LoginRequest, TokenResponse


class LoginRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle_login(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                pass
            except StarletteHTTPException as error:
                if error.status_code != status.HTTP_400_BAD_REQUEST:
                    raise
            return JSONResponse(
                status_code=422,
                content=ErrorResponse(detail="Ожидается JSON с логином и паролем").model_dump(),
            )

        return handle_login


router = APIRouter(tags=["Авторизация"], route_class=LoginRoute)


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
def post_auth_token(credentials: LoginRequest, response: Response) -> TokenResponse:
    try:
        token = issue_token(credentials)
    except AuthUnavailable as error:
        raise auth_unavailable_response() from error
    if token is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный логин или пароль",
        )

    response.headers["Cache-Control"] = "no-store"
    return token
