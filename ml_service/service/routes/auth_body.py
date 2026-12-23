from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException

from service.schemas import ErrorResponse


class AuthBodyRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle_auth_body(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError:
                pass
            except StarletteHTTPException as error:
                if error.status_code != status.HTTP_400_BAD_REQUEST:
                    raise
            return JSONResponse(
                status_code=422,
                content=ErrorResponse(detail="Недопустимый JSON или поля запроса").model_dump(),
            )

        return handle_auth_body
