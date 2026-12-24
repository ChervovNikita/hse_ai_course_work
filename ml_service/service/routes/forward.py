from collections.abc import Callable, Coroutine
from typing import Annotated, Any, Literal, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException

from service.db.dependencies import DatabaseUnavailable
from service.forward import (
    MissingModelParameters,
    ModelPredictor,
    get_model_predictor,
    validate_forward_parameters,
)
from service.routes.experiment_lookup import ExperimentReaderDependency
from service.schemas import (
    ErrorResponse,
    ForwardParameterProblem,
    ForwardRequest,
    ForwardResponse,
    ForwardValidationIssue,
    ForwardValidationResponse,
)
from utils.experiment_ids import PART_A_ARTIFACT_ID
from utils.part_a_inference import (
    ArtifactInputError,
    ArtifactUnavailable,
    PredictionFailed,
)
from utils.part_b_inference import PART_B_ID


class ForwardRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle_forward(request: Request) -> Response:
            try:
                return await handler(request)
            except StarletteHTTPException as error:
                if error.status_code != status.HTTP_400_BAD_REQUEST:
                    raise
                issue = ForwardValidationIssue(
                    loc=["body"], msg="Ожидается JSON в кодировке UTF-8", type="json_invalid"
                )
                return JSONResponse(
                    status_code=422,
                    content=ForwardValidationResponse(detail=[issue]).model_dump(),
                )

        return handle_forward


router = APIRouter(tags=["Предсказания"], route_class=ForwardRoute)


def _parameter_error(
    code: Literal["missing_model_parameters", "invalid_model_parameters"], fields: list[str]
) -> NoReturn:
    raise HTTPException(
        status_code=422,
        detail=ForwardParameterProblem(code=code, fields=fields).model_dump(),
    )


@router.post(
    "/forward",
    response_model=ForwardResponse,
    summary="Предсказать оценку отзыва",
    description="Публичное предсказание готовой моделью, без обучения и сохранения запроса.",
    responses={
        404: {"model": ErrorResponse, "description": "Эксперимент не найден"},
        409: {"model": ErrorResponse, "description": "Эксперимент недоступен для предсказания"},
        422: {"model": ForwardValidationResponse, "description": "Недопустимый вход модели"},
        500: {"model": ErrorResponse, "description": "Предсказание завершилось ошибкой"},
        503: {"model": ErrorResponse, "description": "Недоступна БД или артефакт модели"},
    },
)
def post_forward(
    request: ForwardRequest,
    reader: ExperimentReaderDependency,
    predictor: Annotated[ModelPredictor, Depends(get_model_predictor)],
) -> ForwardResponse:
    try:
        experiment = reader.find_by_id(request.experiment_id)
    except DatabaseUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="База данных каталога недоступна или её схема не готова",
        ) from error
    if experiment is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Эксперимент не найден")
    if not experiment.is_model_available or not (
        PART_A_ARTIFACT_ID.fullmatch(experiment.id) or PART_B_ID.fullmatch(experiment.id)
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Для эксперимента нет подключённой модели предсказания",
        )

    try:
        validate_forward_parameters(experiment, request.optional_parameters)
        rating = predictor(experiment, request.text, request.optional_parameters)
    except MissingModelParameters as error:
        _parameter_error("missing_model_parameters", error.fields)
    except ArtifactInputError as error:
        if error.missing:
            _parameter_error("missing_model_parameters", error.missing)
        _parameter_error("invalid_model_parameters", error.invalid)
    except ArtifactUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Артефакт модели временно недоступен",
        ) from error
    except PredictionFailed as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Не удалось получить предсказание",
        ) from error

    return ForwardResponse.model_validate(
        {"experiment_id": experiment.id, "platform": experiment.platform, "rating": rating}
    )
