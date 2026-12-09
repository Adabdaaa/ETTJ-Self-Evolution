# 在独立 Docker 容器内执行候选工具，宿主显式传入 JSON，并限制运行资源。
"""Execute generated data transformations under an externally managed Docker daemon."""

import json
import re
import subprocess
from threading import Thread
from uuid import uuid4

from langchain_core.tools import StructuredTool

# 设置后续运行要使用的固定文本，保存为`RUNNER`。
RUNNER = """
import json, sys
request = json.load(sys.stdin)
namespace = {}
exec(compile(request["source"], "<candidate>", "exec"), namespace)
result = namespace["run"](request["payload"])
print(json.dumps(result, ensure_ascii=False, allow_nan=False))
"""
# 设为初始值 `16384`，保存为`LIMIT`。
LIMIT = 16_384
# 设为初始值 `4096`，保存为`DIAGNOSTIC_LIMIT`。
DIAGNOSTIC_LIMIT = 4096


# 把容器失败转换成有限诊断文本，不回传候选生成的任意堆栈内容。
def container_diagnostic(raw):
    # Tracebacks can contain source, paths and arbitrary candidate text. Report only known errors.
    line = raw.decode("utf-8", errors="replace").splitlines()[-1:] or [""]
    # 逐项遍历`(('Read-only file system', 'sandbox readonly filesystem denied'), ('Permission denied', 'sandbox permission denied'), ('Network is unreachable', 'sandbox network denied'), ('unable to open database file', 'sqlite database unavailable; use payload rows'), ('no such table', 'sqlite table unavailable; use payload rows'))`，当前项绑定到 `(phrase, code)`。
    for phrase, code in (
        ("Read-only file system", "sandbox readonly filesystem denied"),
        ("Permission denied", "sandbox permission denied"),
        ("Network is unreachable", "sandbox network denied"),
        ("unable to open database file", "sqlite database unavailable; use payload rows"),
        ("no such table", "sqlite table unavailable; use payload rows"),
    ):
        # 检查 `phrase.lower() in line[0].lower()`，满足该条件才走这个分支。
        if phrase.lower() in line[0].lower():
            # 引用现有的 `code`，将结果交回调用方。
            return code
    # 调用 `re.match` 处理本步数据，保存为`match`。
    match = re.match(
        r"^(?:[a-z][a-z0-9_]*\.)?(TypeError|ValueError|KeyError|IndexError|NameError|SyntaxError|"
        r"AttributeError|ImportError|ModuleNotFoundError|ZeroDivisionError|FileNotFoundError):", line[0]
    )
    # 根据 `match` 选择本步使用的值，将结果交回调用方。
    return match.group(1) if match else "container did not produce a valid result"



# 将候选工具执行与宿主进程、凭据和数据库隔离。
class ToolContainer:
    # 初始化本对象持有的依赖及跨步骤复用的状态。
    def __init__(self, image):
        # Resolve a local image to its immutable ID so every candidate uses the same environment.
        checked = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            check=True, capture_output=True, text=True, timeout=15,
        )
        # 调用 `checked.stdout.strip` 处理本步数据，保存为`image`。
        self.image = checked.stdout.strip()

    # 通过标准输入发送有上限的源码与 JSON 参数，不挂载宿主目录。
    def invoke(self, source, payload):
        # 检查 `not isinstance(payload, dict)`，满足该条件才走这个分支。
        if not isinstance(payload, dict):
            # 抛出 `ValueError('Tool payload must be an object')`，阻止无效输入继续进入后续流程。
            raise ValueError("Tool payload must be an object")
        # 调用 `json.dumps({'source': source, 'payload': payload}, allow_nan=False).encode` 处理本步数据，保存为当前调用请求。
        request = json.dumps({"source": source, "payload": payload}, allow_nan=False).encode()
        # 检查 `len(request) > 65536`，满足该条件才走这个分支。
        if len(request) > 65_536:
            # 抛出 `ValueError('Tool input exceeds the request limit')`，阻止无效输入继续进入后续流程。
            raise ValueError("Tool input exceeds the request limit")
        # 计算 `f'ettj-tool-{uuid4().hex}'`，保存为`name`。
        name = f"ettj-tool-{uuid4().hex}"
        # 汇集成列表，保存为`command`。
        command = [
            "docker", "run", "--name", name, "--pull", "never", "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--log-driver", "none", "--pids-limit", "32", "--memory", "128m",
            "--memory-swap", "128m", "--cpus", "0.5", "--user", "65534:65534", "-i",
            "--entrypoint", "python", self.image, "-I", "-B", "-c", RUNNER,
        ]
        # 调用 `bytearray` 处理本步数据，保存为`output`。
        output = bytearray()
        # 调用 `bytearray` 处理本步数据，保存为`errors`。
        errors = bytearray()
        # 用上下文管理器管理 `subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)` 的生命周期。
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as process:
            # 独立收集标准输出，超出上限时不继续累积。
            def read_output():
                # 调用 `output.extend` 处理本步数据。
                output.extend(process.stdout.read(LIMIT + 1))
                # 检查 `len(output) > LIMIT`，满足该条件才走这个分支。
                if len(output) > LIMIT:
                    # 调用 `process.kill` 处理本步数据。
                    process.kill()

            # 限量收集标准错误，保留报告失败原因所需的信息。
            def read_errors():
                # 调用 `errors.extend` 处理本步数据。
                errors.extend(process.stderr.read(DIAGNOSTIC_LIMIT + 1))
                # 检查 `len(errors) > DIAGNOSTIC_LIMIT`，满足该条件才走这个分支。
                if len(errors) > DIAGNOSTIC_LIMIT:
                    # 调用 `process.kill` 处理本步数据。
                    process.kill()

            # 通过单独线程送入请求，避免读写一端阻塞时互相等候。
            def write_input():
                # 把可能失败的操作放入显式异常处理范围。
                try:
                    # 用上下文管理器管理 `process.stdin` 的生命周期。
                    with process.stdin:
                        # 调用 `process.stdin.write` 处理本步数据。
                        process.stdin.write(request)
                # 捕获 `OSError`，进入本地错误处理。
                except OSError:
                    # 复用基类行为，不在这里增加额外实现。
                    pass

            # 调用 `Thread` 处理本步数据，保存为`reader`。
            reader = Thread(target=read_output, daemon=True)
            # 调用 `Thread` 处理本步数据，保存为`writer`。
            writer = Thread(target=write_input, daemon=True)
            # 调用 `reader.start` 处理本步数据。
            reader.start()
            # 调用 `writer.start` 处理本步数据。
            writer.start()
            # 调用 `Thread` 处理本步数据，保存为`error_reader`。
            error_reader = Thread(target=read_errors, daemon=True)
            # 调用 `error_reader.start` 处理本步数据。
            error_reader.start()
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 调用 `process.wait` 处理本步数据。
                process.wait(timeout=12)
                # 用指定分隔符连接各项。
                reader.join(timeout=2)
                # 用指定分隔符连接各项。
                error_reader.join(timeout=2)
                # 检查 `reader.is_alive() or error_reader.is_alive() or len(output) > LIMIT or (len(errors) > DIAGNOSTIC_LIMIT)`，满足该条件才走这个分支。
                if reader.is_alive() or error_reader.is_alive() or len(output) > LIMIT or len(errors) > DIAGNOSTIC_LIMIT:
                    # 抛出 `ValueError('Tool exceeded its output limit')`，阻止无效输入继续进入后续流程。
                    raise ValueError("Tool exceeded its output limit")
                # 检查 `process.returncode`，满足该条件才走这个分支。
                if process.returncode:
                    # 抛出 `ValueError(container_diagnostic(errors))`，阻止无效输入继续进入后续流程。
                    raise ValueError(container_diagnostic(errors))
                # 把可能失败的操作放入显式异常处理范围。
                try:
                    # 成功退出还不够，标准输出必须可以解析为单个 JSON 值。
                    return json.loads(output)
                # 捕获 `ValueError`，进入本地错误处理。
                except ValueError as exc:
                    # 抛出 `ValueError('Tool stdout must contain exactly one JSON value')`，阻止无效输入继续进入后续流程。
                    raise ValueError("Tool stdout must contain exactly one JSON value") from exc
            # 捕获 `subprocess.TimeoutExpired`，进入本地错误处理。
            except subprocess.TimeoutExpired as exc:
                # 调用 `process.kill` 处理本步数据。
                process.kill()
                # 抛出 `ValueError('Tool exceeded its execution time limit')`，阻止无效输入继续进入后续流程。
                raise ValueError("Tool exceeded its execution time limit") from exc
            finally:
                # 调用 `subprocess.run` 处理本步数据。
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=15, check=False)
                # 用指定分隔符连接各项。
                writer.join(timeout=2)

    # 为 Runtime 注册候选工具，但真实执行仍走容器入口。
    def tool(self, name, description, source):
        # 封装 `transform` 对应的职责；输入为 运行时传给候选工具的 JSON 数据。
        def transform(payload: dict) -> str:
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 将对象序列化为 JSON 文本，将结果交回调用方。
                return json.dumps(self.invoke(source, payload), ensure_ascii=False)
            # 捕获 `(ValueError, OSError, subprocess.SubprocessError)`，进入本地错误处理。
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                # 计算 `f'Tool error: {exc}'`，将结果交回调用方。
                return f"Tool error: {exc}"

        # 调用 `StructuredTool.from_function` 处理本步数据，将结果交回调用方。
        return StructuredTool.from_function(transform, name=name, description=description)
