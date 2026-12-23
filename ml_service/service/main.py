from fastapi import FastAPI

from service.routes.auth_register import router as auth_register_router
from service.routes.auth_token import router as auth_token_router
from service.routes.compare import router as compare_router
from service.routes.experiment_detail import router as experiment_detail_router
from service.routes.experiment_metrics import router as experiment_metrics_router
from service.routes.experiments import router as experiments_router
from service.routes.forward import router as forward_router
from service.routes.health import router as health_router
from service.routes.info import router as info_router

app = FastAPI(title="Каталог экспериментов", swagger_ui_parameters={"persistAuthorization": False})
app.include_router(info_router)
app.include_router(health_router)
app.include_router(experiments_router)
app.include_router(experiment_detail_router)
app.include_router(experiment_metrics_router)
app.include_router(compare_router)
app.include_router(auth_token_router)
app.include_router(auth_register_router)
app.include_router(forward_router)
