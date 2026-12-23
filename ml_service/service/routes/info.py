from fastapi import APIRouter, status

from service.schemas import InfoResponse

router = APIRouter(tags=["Сервис"])


@router.get(
    "/info",
    response_model=InfoResponse,
    status_code=status.HTTP_200_OK,
    summary="Описание сервиса",
    description="Публичное описание исследования и охвата каталога. Не обращается к БД.",
)
def get_info() -> InfoResponse:
    return InfoResponse(
        name="Каталог экспериментов",
        description="Результаты экспериментов по предсказанию оценки отзыва на Wildberries и Amazon",
        parts=["A"],
        platforms=["wb", "amazon"],
        metrics=["macro_f1", "mae", "accuracy", "f1"],
    )
