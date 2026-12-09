# 检查查询层的只读边界和结果处理。
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from ettj.tools import sql


# 封装 `ReadOnlyRejected` 对应的职责。
class ReadOnlyRejected:
    # 封装 `execute` 对应的职责；输入为 `statement`。
    def execute(self, statement):
        # 检查 `statement == 'SET SESSION TRANSACTION READ ONLY'`，满足该条件才走这个分支。
        if statement == "SET SESSION TRANSACTION READ ONLY":
            # 抛出 `OperationalError(statement, {}, RuntimeError('read-only setup rejected'))`，阻止无效输入继续进入后续流程。
            raise OperationalError(statement, {}, RuntimeError("read-only setup rejected"))

    # 封装 `close` 对应的职责。
    def close(self):
        # 复用基类行为，不在这里增加额外实现。
        pass


# 独立复现 `readonly_initialization_failure_rejects_connection` 对应的回归场景。
def test_readonly_initialization_failure_rejects_connection(monkeypatch):
    # 调用 `create_engine` 处理本步数据，保存为建立数据库会话的 SQLAlchemy 引擎。
    engine = create_engine("sqlite://")
    # 调用 `monkeypatch.setattr` 处理本步数据。
    monkeypatch.setattr(sql, "create_engine", lambda *args, **kwargs: engine)
    # 调用 `monkeypatch.setattr` 处理本步数据。
    monkeypatch.setattr(sql, "settings", type("Settings", (), {
        **(vars(sql.settings) | {"sql_read_only": True}),
        "mysql_url": lambda self: "sqlite://",
    })())
    # 调用 `sql.get_engine.cache_clear` 处理本步数据。
    sql.get_engine.cache_clear()
    # 把可能失败的操作放入显式异常处理范围。
    try:
        # 调用 `sql.get_engine` 处理本步数据。
        sql.get_engine()
        # 用上下文管理器管理 `pytest.raises(OperationalError, match='read-only setup rejected')` 的生命周期。
        with pytest.raises(OperationalError, match="read-only setup rejected"):
            # 逐项遍历`list(engine.pool.dispatch.connect)[-1:]`，当前项绑定到 `listener`。
            for listener in list(engine.pool.dispatch.connect)[-1:]:
                # 调用 `listener` 处理本步数据。
                listener(type("Connection", (), {"cursor": lambda self: ReadOnlyRejected()})(), None)
    finally:
        # 调用 `sql.get_engine.cache_clear` 处理本步数据。
        sql.get_engine.cache_clear()
