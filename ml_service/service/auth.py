import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hmac import compare_digest
from pathlib import Path
from secrets import token_urlsafe
from typing import Annotated

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import (
    HashingError,
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from bd.models import AccessLevel, AuthUser
from service.schemas import LoginRequest, TokenResponse, Username

TOKEN_LIFETIME = timedelta(minutes=30)
TOKEN_ALGORITHM = "HS256"
TOKEN_ISSUER = "ml-service"
TOKEN_AUDIENCE = "ml-service-api"
PASSWORD_HASHER = PasswordHasher()
BEARER = HTTPBearer(
    scheme_name="ExperimentCatalogToken", bearerFormat="JWT", auto_error=False
)


class AuthUnavailable(RuntimeError):
    """Local authentication settings are missing or invalid."""


class AccessClaims(BaseModel):
    model_config = ConfigDict(strict=True)

    sub: Username
    assess: AccessLevel


def _secret_file(variable: str) -> Path:
    value = os.getenv(variable)
    if not value or not Path(value).is_absolute():
        raise AuthUnavailable
    return Path(value)


def registration_access(code: SecretStr | None) -> AccessLevel:
    if code is None:
        return "read"
    try:
        expected = _secret_file("ML_REGISTER_WRITE_CODE_FILE").read_bytes().rstrip(b"\r\n")
    except OSError as error:
        raise AuthUnavailable from error
    if not 32 <= len(expected) <= 256 or any(byte <= 32 or byte >= 127 for byte in expected):
        raise AuthUnavailable
    if not compare_digest(code.get_secret_value().encode("utf-8"), expected):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Неверный код регистрации")
    return "write"


def hash_password(password: SecretStr) -> str:
    try:
        return PASSWORD_HASHER.hash(password.get_secret_value())
    except HashingError as error:
        raise AuthUnavailable from error


def _load_signing_key() -> bytes:
    try:
        key = _secret_file("ML_JWT_SECRET_FILE").read_bytes().rstrip(b"\r\n")
    except OSError as error:
        raise AuthUnavailable from error
    if len(key) < 32 or b"\n" in key or b"\r" in key:
        raise AuthUnavailable
    return key


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return PASSWORD_HASHER.hash(token_urlsafe(32))


def issue_token(credentials: LoginRequest, account: AuthUser | None) -> TokenResponse | None:
    key = _load_signing_key()
    dummy_hash = _dummy_hash()
    stored_hash = account.password_hash if account is not None else dummy_hash
    try:
        PASSWORD_HASHER.verify(stored_hash, credentials.password.get_secret_value())
    except VerifyMismatchError:
        return None
    except (InvalidHashError, VerificationError) as error:
        raise AuthUnavailable from error
    if account is None:
        return None

    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {
            "sub": account.username,
            "assess": account.assess,
            "iat": now,
            "exp": now + TOKEN_LIFETIME,
            "iss": TOKEN_ISSUER,
            "aud": TOKEN_AUDIENCE,
        },
        key=key,
        algorithm=TOKEN_ALGORITHM,
    )
    return TokenResponse(
        access_token=token, token_type="bearer", expires_in=int(TOKEN_LIFETIME.total_seconds())
    )


def auth_unavailable_response() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Авторизация временно недоступна",
    )


def _invalid_token() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Требуется действительный токен",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER)],
) -> AccessClaims:
    if credentials is None:
        raise _invalid_token()
    try:
        claims = jwt.decode(
            credentials.credentials,
            key=_load_signing_key(),
            algorithms=[TOKEN_ALGORITHM],
            issuer=TOKEN_ISSUER,
            audience=TOKEN_AUDIENCE,
            options={"require": ["sub", "assess", "iss", "aud", "iat", "exp"]},
        )
        return AccessClaims.model_validate(claims)
    except AuthUnavailable as error:
        raise auth_unavailable_response() from error
    except (jwt.InvalidTokenError, ValidationError) as error:
        raise _invalid_token() from error


def require_experiment_writer(user: Annotated[AccessClaims, Depends(require_user)]) -> AccessClaims:
    if user.assess != "write":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Нет права запускать эксперименты",
        )
    return user
