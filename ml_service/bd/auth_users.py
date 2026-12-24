from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from bd.models import AccessLevel, AuthUser


def add_user(session: Session, username: str, password_hash: str, assess: AccessLevel) -> bool:
    statement = (
        insert(AuthUser)
        .values(username=username, password_hash=password_hash, assess=assess)
        .on_conflict_do_nothing(index_elements=[AuthUser.username])
        .returning(AuthUser.username)
    )
    return session.execute(statement).scalar_one_or_none() is not None
