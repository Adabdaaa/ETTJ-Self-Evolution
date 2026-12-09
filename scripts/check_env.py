# 启动前诊断模型和数据库配置；独立检查，便于定位缺失的环节。
"""环境体检：python scripts/check_env.py

不依赖模型，检查 Python、依赖包、.env 必填项、数据库连通与存储目录。
"""

from __future__ import annotations

import importlib.metadata as md
import sys
from pathlib import Path

# 引用现有的 `Path(__file__).resolve().parent.parent`，保存为`ROOT`。
ROOT = Path(__file__).resolve().parent.parent
# 检查 `str(ROOT) not in sys.path`，满足该条件才走这个分支。
if str(ROOT) not in sys.path:
    # 调用 `sys.path.insert` 处理本步数据。
    sys.path.insert(0, str(ROOT))

# 汇集成列表，保存为`PACKAGES`。
PACKAGES = [
    "langchain",
    "langchain-core",
    "langgraph",
    "langgraph-checkpoint-sqlite",
    "sqlalchemy",
    "pymysql",
    "python-dotenv",
    "langsmith",
]


# 核对`packages`。
def check_packages() -> bool:
    # 设为初始值 `True`，保存为`ok`。
    ok = True
    # 将这一步的状态输出到终端。
    print("依赖包:")
    # 逐项遍历`PACKAGES`，当前项绑定到 `name`。
    for name in PACKAGES:
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 将这一步的状态输出到终端。
            print(f"  {name:32s} {md.version(name)}")
        # 捕获 `md.PackageNotFoundError`，进入本地错误处理。
        except md.PackageNotFoundError:
            # 设为初始值 `False`，保存为`ok`。
            ok = False
            # 将这一步的状态输出到终端。
            print(f"  {name:32s} 缺失")
    # 引用现有的 `ok`，将结果交回调用方。
    return ok


# 核对进程读取的环境配置。
def check_env() -> bool:
    from ettj.config import settings

    # 将这一步的状态输出到终端。
    print("\n配置:")
    # 将这一步的状态输出到终端。
    print(f"  模型: {settings.model}")
    # 将这一步的状态输出到终端。
    print(f"  数据库: {settings.mask_mysql()}")
    # 将这一步的状态输出到终端。
    print(f"  只读: {settings.sql_read_only}")
    # 调用 `settings.missing_required` 处理本步数据，保存为`missing`。
    missing = settings.missing_required()
    # 检查 `missing`，满足该条件才走这个分支。
    if missing:
        # 将这一步的状态输出到终端。
        print(f"  缺少必填项: {', '.join(missing)}")
    # 计算 `not missing`，将结果交回调用方。
    return not missing


# 核对`paths`。
def check_paths() -> bool:
    from ettj.config import settings

    # 设为初始值 `True`，保存为`ok`。
    ok = True
    # 将这一步的状态输出到终端。
    print("\n路径:")
    # 逐项遍历`[('日志目录', settings.resolve(settings.log_dir)), ('数据目录', settings.resolve(settings.data_dir)), ('checkpoint', settings.checkpoint_path)]`，当前项绑定到 `(label, path)`。
    for label, path in [
        ("日志目录", settings.resolve(settings.log_dir)),
        ("数据目录", settings.resolve(settings.data_dir)),
        ("checkpoint", settings.checkpoint_path),
    ]:
        # 把可能失败的操作放入显式异常处理范围。
        try:
            # 创建本轮所需目录。
            path.parent.mkdir(parents=True, exist_ok=True)
            # 将这一步的状态输出到终端。
            print(f"  {label:12s} {path}")
        # 捕获 `Exception`，进入本地错误处理。
        except Exception as exc:
            # 设为初始值 `False`，保存为`ok`。
            ok = False
            # 将这一步的状态输出到终端。
            print(f"  {label:12s} 不可写: {exc}")
    # 引用现有的 `ok`，将结果交回调用方。
    return ok


# 核对`db`。
def check_db() -> bool:
    from ettj.config import settings

    # 检查 `settings.missing_required()`，满足该条件才走这个分支。
    if settings.missing_required():
        # 将这一步的状态输出到终端。
        print("\n数据库: 跳过（配置不完整）")
        # 设为初始值 `False`，将结果交回调用方。
        return False
    # 把可能失败的操作放入显式异常处理范围。
    try:
        from ettj.tools.sql import get_engine, list_tables

        # 用上下文管理器管理 `get_engine().connect()` 的生命周期。
        with get_engine().connect() as conn:
            # 调用 `conn.exec_driver_sql('SELECT VERSION()').scalar` 处理本步数据，保存为当前 Harness 版本。
            version = conn.exec_driver_sql("SELECT VERSION()").scalar()
            # 调用 `conn.exec_driver_sql('SELECT DATABASE()').scalar` 处理本步数据，保存为`database`。
            database = conn.exec_driver_sql("SELECT DATABASE()").scalar()
        # 调用 `list_tables` 处理本步数据，保存为`tables`。
        tables = list_tables()
        # 将这一步的状态输出到终端。
        print(f"\n数据库: 连接成功 | MySQL {version} | 库 {database} | 表 {len(tables)} 张")
        # 设为初始值 `True`，将结果交回调用方。
        return True
    # 捕获 `Exception`，进入本地错误处理。
    except Exception as exc:
        # 将这一步的状态输出到终端。
        print(f"\n数据库: 连接失败 -> {exc}")
        # 设为初始值 `False`，将结果交回调用方。
        return False


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main() -> int:
    # 将这一步的状态输出到终端。
    print(f"Python {sys.version.split()[0]}  ({sys.executable})\n")
    # 组织 `依赖`、`配置`、`路径`、`数据库` 字段，保存为`results`。
    results = {
        "依赖": check_packages(),
        "配置": check_env(),
        "路径": check_paths(),
        "数据库": check_db(),
    }
    # 将这一步的状态输出到终端。
    print("\n汇总: " + ", ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in results.items()))
    # 根据 `all(results.values())` 选择本步使用的值，将结果交回调用方。
    return 0 if all(results.values()) else 1


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 抛出 `SystemExit(main())`，阻止无效输入继续进入后续流程。
    raise SystemExit(main())
