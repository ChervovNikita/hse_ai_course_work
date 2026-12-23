FROM python:3.14-slim

ARG ML_UID=10001
ARG ML_GID=10001
RUN test "$ML_UID" -ne 0 && test "$ML_GID" -ne 0 \
    && (getent group "$ML_GID" >/dev/null || groupadd --gid "$ML_GID" mlservice) \
    && useradd --uid "$ML_UID" --gid "$ML_GID" --create-home mlservice

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/ml_service

WORKDIR /app
COPY ml_service/bd/requirements.txt ml_service/bd/requirements.txt
COPY ml_service/service/requirements.txt ml_service/service/requirements.txt
COPY ml_service/utils/requirements.txt ml_service/utils/requirements.txt
RUN python -m pip install --no-cache-dir \
    -r ml_service/service/requirements.txt -r ml_service/utils/requirements.txt

COPY ml_service/bd/ ml_service/bd/
COPY ml_service/service/ ml_service/service/
COPY ml_service/utils/ ml_service/utils/
COPY experiments/part_a/common.py experiments/part_a/results.csv experiments/part_a/
COPY ml/prepare_splits.py ml/prepare_splits.py

WORKDIR /app/ml_service
USER mlservice
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
