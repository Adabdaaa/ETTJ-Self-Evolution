import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from ettj.tools import sql


class ReadOnlyRejected:
    def execute(self, statement):
        if statement == "SET SESSION TRANSACTION READ ONLY":
            raise OperationalError(statement, {}, RuntimeError("read-only setup rejected"))

    def close(self):
        pass


def test_readonly_initialization_failure_rejects_connection(monkeypatch):
    engine = create_engine("sqlite://")
    monkeypatch.setattr(sql, "create_engine", lambda *args, **kwargs: engine)
    monkeypatch.setattr(sql, "settings", type("Settings", (), {
        **(vars(sql.settings) | {"sql_read_only": True}),
        "mysql_url": lambda self: "sqlite://",
    })())
    sql.get_engine.cache_clear()
    try:
        sql.get_engine()
        with pytest.raises(OperationalError, match="read-only setup rejected"):
            for listener in list(engine.pool.dispatch.connect)[-1:]:
                listener(type("Connection", (), {"cursor": lambda self: ReadOnlyRejected()})(), None)
    finally:
        sql.get_engine.cache_clear()
