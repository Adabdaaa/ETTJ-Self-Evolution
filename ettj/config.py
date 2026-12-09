# 统一解析运行参数与环境变量；配置错误应在连接外部服务前暴露。
"""配置层：统一从项目根 .env 读取，任何模块都不直接读 os.environ。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 引用现有的 `Path(__file__).resolve().parent.parent`，保存为`PROJECT_ROOT`。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 调用 `load_dotenv` 处理本步数据。
load_dotenv(PROJECT_ROOT / ".env", override=False)


# 封装 `_str` 对应的职责；输入为 `name`、`default`。
def _str(name: str, default: str = "") -> str:
    # 调用 `(os.getenv(name) or default).strip` 处理本步数据，将结果交回调用方。
    return (os.getenv(name) or default).strip()


# 封装 `_int` 对应的职责；输入为 `name`、`default`。
def _int(name: str, default: int) -> int:
    # 从当前进程环境读取配置，保存为`raw`。
    raw = os.getenv(name)
    # 根据 `raw and raw.strip()` 选择本步使用的值，将结果交回调用方。
    return int(raw.strip()) if raw and raw.strip() else default


# 封装 `_float` 对应的职责；输入为 `name`、`default`。
def _float(name: str, default: float) -> float:
    # 从当前进程环境读取配置，保存为`raw`。
    raw = os.getenv(name)
    # 根据 `raw and raw.strip()` 选择本步使用的值，将结果交回调用方。
    return float(raw.strip()) if raw and raw.strip() else default


# 对常见的开关文本进行统一归一化；没配置时使用声明的默认值。
def _bool(name: str, default: bool) -> bool:
    # 从当前进程环境读取配置，保存为`raw`。
    raw = os.getenv(name)
    # 检查 `raw is None or not raw.strip()`，满足该条件才走这个分支。
    if raw is None or not raw.strip():
        # 引用现有的 `default`，将结果交回调用方。
        return default
    # 按 `raw.strip().lower() in {'1', 'true', 'yes', 'on'}` 计算，将结果交回调用方。
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
# 以同一数据类集中声明模型、SQL、存储与可选追踪设置。
class Settings:
    # 运行环境
    app_env: str
    # 声明`log_level`的类型。
    log_level: str
    # 声明`log_dir`的类型。
    log_dir: str
    # 声明`data_dir`的类型。
    data_dir: str

    # 模型
    model: str
    # 声明`temperature`的类型。
    temperature: float
    # 声明`max_tokens`的类型。
    max_tokens: int | None
    # 声明`deepseek_api_key`的类型。
    deepseek_api_key: str
    # 声明`openai_api_key`的类型。
    openai_api_key: str
    # 声明`anthropic_api_key`的类型。
    anthropic_api_key: str

    # 火山方舟
    volc_api_key: str
    # 声明`volc_base_url`的类型。
    volc_base_url: str

    # 数据库
    mysql_host: str
    # 声明`mysql_port`的类型。
    mysql_port: int
    # 声明`mysql_user`的类型。
    mysql_user: str
    # 声明`mysql_password`的类型。
    mysql_password: str
    # 声明`mysql_db`的类型。
    mysql_db: str
    # 声明`mysql_uri_raw`的类型。
    mysql_uri_raw: str
    # 声明`mysql_pool_size`的类型。
    mysql_pool_size: int
    # 声明`mysql_connect_timeout`的类型。
    mysql_connect_timeout: int

    # SQL 只读策略
    sql_read_only: bool
    # 声明`sql_max_rows`的类型。
    sql_max_rows: int
    # 声明`sql_max_chars`的类型。
    sql_max_chars: int
    # 声明`sql_sample_rows`的类型。
    sql_sample_rows: int
    # 声明`sql_statement_timeout_ms`的类型。
    sql_statement_timeout_ms: int

    # 存储
    checkpoint_db: str

    # LangSmith
    langsmith_tracing: bool
    # 声明`langsmith_api_key`的类型。
    langsmith_api_key: str
    # 声明`langsmith_project`的类型。
    langsmith_project: str
    # 声明`langsmith_endpoint`的类型。
    langsmith_endpoint: str

    @classmethod
    # 按字段读取环境变量，避免多个子模块各自解释同一个配置项。
    def from_env(cls) -> "Settings":
        # 调用 `cls` 处理本步数据，将结果交回调用方。
        return cls(
            app_env=_str("APP_ENV", "dev"),
            log_level=_str("LOG_LEVEL", "INFO").upper(),
            log_dir=_str("LOG_DIR", "./logs"),
            data_dir=_str("DATA_DIR", "./data"),
            model=_str("MODEL", "deepseek:deepseek-chat"),
            temperature=_float("MODEL_TEMPERATURE", 0.0),
            max_tokens=_int("MODEL_MAX_TOKENS", 0) or None,
            deepseek_api_key=_str("DEEPSEEK_API_KEY"),
            openai_api_key=_str("OPENAI_API_KEY"),
            anthropic_api_key=_str("ANTHROPIC_API_KEY"),
            volc_api_key=_str("VOLC_API_KEY") or _str("VOLCENGINE_API_KEY") or _str("ARK_API_KEY"),
            volc_base_url=(
                _str("VOLC_BASE_URL")
                or _str("VOLCENGINE_BASE_URL")
                or "https://ark.cn-beijing.volces.com/api/v3"
            ),
            mysql_host=_str("MYSQL_HOST", "127.0.0.1"),
            mysql_port=_int("MYSQL_PORT", 3306),
            mysql_user=_str("MYSQL_USER", "ettj_ro"),
            mysql_password=_str("MYSQL_PASSWORD"),
            mysql_db=_str("MYSQL_DB"),
            mysql_uri_raw=_str("MYSQL_URI"),
            mysql_pool_size=_int("MYSQL_POOL_SIZE", 5),
            mysql_connect_timeout=_int("MYSQL_CONNECT_TIMEOUT", 10),
            sql_read_only=_bool("SQL_READ_ONLY", True),
            sql_max_rows=_int("SQL_MAX_ROWS", 100),
            sql_max_chars=_int("SQL_MAX_CHARS", 12000),
            sql_sample_rows=_int("SQL_SAMPLE_ROWS", 3),
            sql_statement_timeout_ms=_int("SQL_STATEMENT_TIMEOUT_MS", 15000),
            checkpoint_db=_str("CHECKPOINT_DB", "./data/checkpoints.sqlite"),
            langsmith_tracing=_bool("LANGSMITH_TRACING", False),
            langsmith_api_key=_str("LANGSMITH_API_KEY"),
            langsmith_project=_str("LANGSMITH_PROJECT", "ETTJ"),
            langsmith_endpoint=_str("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"),
        )

    # ------------------------------------------------------------- 路径
    # 相对路径以项目根目录为准，使不同启动目录使用同一位置。
    def resolve(self, relative: str) -> Path:
        # 调用 `Path` 处理本步数据，保存为本次读取或写入的路径。
        path = Path(relative)
        # 根据 `path.is_absolute()` 选择本步使用的值，将结果交回调用方。
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    # 封装 `checkpoint_path` 对应的职责。
    def checkpoint_path(self) -> Path:
        # 调用 `self.resolve` 处理本步数据，将结果交回调用方。
        return self.resolve(self.checkpoint_db)

    # ------------------------------------------------------------- 连接串
    # 优先使用完整连接地址；否则从分开的配置字段构造 SQLAlchemy URL。
    def mysql_url(self) -> "URL":
        # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
        """用 URL 对象而不是字符串，密码里的 @ : / 等字符不会被拼坏。"""
        from sqlalchemy.engine import URL, make_url

        # 检查 `self.mysql_uri_raw`，满足该条件才走这个分支。
        if self.mysql_uri_raw:
            # 调用 `make_url` 处理本步数据，将结果交回调用方。
            return make_url(self.mysql_uri_raw)
        # 调用 `URL.create` 处理本步数据，将结果交回调用方。
        return URL.create(
            "mysql+pymysql",
            username=self.mysql_user,
            password=self.mysql_password,
            host=self.mysql_host,
            port=self.mysql_port,
            database=self.mysql_db,
            query={"charset": "utf8mb4"},
        )

    # 生成可展示的数据库目标描述，不拼接密码。
    def mask_mysql(self) -> str:
        # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
        """给日志用的脱敏描述，不含密码。"""
        # 按 `self.mysql_db or '(未指定库)'` 计算，保存为`target`。
        target = self.mysql_db or "(未指定库)"
        # 计算 `f'{self.mysql_user}@{self.mysql_host}:{self.mysql_port}/{target}'`，将结果交回调用方。
        return f"{self.mysql_user}@{self.mysql_host}:{self.mysql_port}/{target}"

    # ------------------------------------------------------------- 校验
    # 明确返回缺失的配置名，方便环境检查脚本报告，而不是直接发起连接。
    def missing_required(self) -> list[str]:
        # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
        """启动前检查必填项，返回缺失的环境变量名。"""
        # 汇集成列表，保存为`missing`。
        missing: list[str] = []
        # 检查 `not self.mysql_uri_raw`，满足该条件才走这个分支。
        if not self.mysql_uri_raw:
            # 检查 `not self.mysql_db`，满足该条件才走这个分支。
            if not self.mysql_db:
                # 将本项记入有序记录。
                missing.append("MYSQL_DB")
            # 检查 `not self.mysql_user`，满足该条件才走这个分支。
            if not self.mysql_user:
                # 将本项记入有序记录。
                missing.append("MYSQL_USER")
        # 调用 `self.model.split(':', 1)[0].lower` 处理本步数据，保存为`provider`。
        provider = self.model.split(":", 1)[0].lower()
        # 检查 `provider in {'volcengine', 'volc', 'ark', 'doubao', 'volces'}`，满足该条件才走这个分支。
        if provider in {"volcengine", "volc", "ark", "doubao", "volces"}:
            # 设为初始值 `'volcengine'`，保存为`provider`。
            provider = "volcengine"
        # 组织 `deepseek`、`openai`、`anthropic`、`volcengine` 字段，保存为`key_map`。
        key_map = {
            "deepseek": ("DEEPSEEK_API_KEY", self.deepseek_api_key),
            "openai": ("OPENAI_API_KEY", self.openai_api_key),
            "anthropic": ("ANTHROPIC_API_KEY", self.anthropic_api_key),
            "volcengine": ("VOLC_API_KEY", self.volc_api_key),
        }
        # 检查 `provider in key_map`，满足该条件才走这个分支。
        if provider in key_map:
            # 从 `key_map` 提取 `provider` 对应的数据，保存为`(name, value)`。
            name, value = key_map[provider]
            # 检查 `not value`，满足该条件才走这个分支。
            if not value:
                # 将本项记入有序记录。
                missing.append(name)
        # 引用现有的 `missing`，将结果交回调用方。
        return missing


# 调用 `Settings.from_env` 处理本步数据，保存为初始化后可复用的配置。
settings = Settings.from_env()
