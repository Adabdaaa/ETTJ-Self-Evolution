# 把候选组件投影成虚拟文件，供 Minimal 版本通过五个工具操作；不是宿主真实文件系统。
"""Read and write a bounded virtual candidate tree through five tools."""

# 引入 `json`，用于处理实验产物和工具的 JSON 数据。
import json
# 引入 `re`，用于检查虚拟组件文件路径的完整形状。
import re

# 引入 `StructuredTool`，用于将带类型和文档说明的函数注册为模型工具。
from langchain_core.tools import StructuredTool

# 引入 `CandidateLab`，用于复用候选工作台的边界和生命周期。
from ettj.autonomous import CandidateLab, PAYLOAD_PROTOCOL, limited_json


# 在共享 CandidateLab 上只替换模型看到的接口，不重写资格与权限校验。
class MinimalWorkspace(CandidateLab):
    # 根据当前版本临时生成虚拟视图，路径不映射宿主硬盘。
    def tree(self):
        # 引用现有的 `current`，保存为当前 Harness 版本。
        version = self.current
        # 组织 `prompt.md`、`host/facts.md`、`host/runtime.md`、`host/history.json`、`host/status.json` 字段，保存为`files`。
        files = {
            # 填充 `prompt.md`，让后续环节可以按名读取。
            "prompt.md": version.prompt,
            # 将宿主固定事实放入只读区。
            "host/facts.md": self.facts,
            # 提供工具载荷契约，不开放其写权限。
            "host/runtime.md": PAYLOAD_PROTOCOL,
            # 用摘要公开既往研发记录。
            "host/history.json": limited_json(self.history),
            # 通过虚拟状态页提供用量与候选元数据。
            "host/status.json": limited_json({
                # 填充 `version`，让后续环节可以按名读取。
                "version": version.version, "group": self.group, "edits": self.edits,
                # 填充 `tool_tests`，让后续环节可以按名读取。
                "tool_tests": self.tool_tests, "development_reruns": self.dev_runs,
            # 结束当前多行结构，随后继续同一表达式。
            }),
        # 结束当前多行结构。
        }
        # 调用 `files.update` 处理本步数据。
        files.update({f"skills/{name}.md": text for name, text in version.skills})
        # 调用 `files.update` 处理本步数据。
        files.update({f"tools/{name}.json": json.dumps({"description": description, "source": source},
                                                      # 只暴露本轮开发案例视图；正式验证仍由宿主保留。
                                                      ensure_ascii=False)
                      # 对多行推导式中的输入继续遍历或筛选。
                      for name, description, source in version.tools})
        # 调用 `files.update` 处理本步数据。
        files.update({f"development/{key}.json": limited_json({
            # 填充 `case`，让后续环节可以按名读取。
            "case": key, "question": task[1], "trace": self.traces.get(key, {}).get("answer"),
            # 填充 `passed`，让后续环节可以按名读取。
            "passed": self.traces.get(key, {}).get("correct"), "reference": task[2],
            # 填充 `recent_calls`，让后续环节可以按名读取。
            "recent_calls": [call for msg in self.traces.get(key, {}).get("messages", [])
                             # 对多行推导式中的输入继续遍历或筛选。
                             for call in msg.get("tool_calls", [])][-2:],
        # 结束当前多行结构。
        }) for key, task in self.cases.items()})
        # 引用现有的 `files`，将结果交回调用方。
        return files

    # 将虚拟文件操作翻译成 CandidateLab 可审核的结构化编辑。
    def write(self, path, content, operation):
        # Prompt 允许覆盖或追加，不能通过该接口删除。
        if path == "prompt.md" and operation in {"write", "append"}:
            # 调用 `self.edit` 处理本步数据，将结果交回调用方。
            return self.edit([{"kind": "prompt", "op": "rewrite" if operation == "write" else "append",
                               # 填充 `text`，让后续环节可以按名读取。
                               "text": content}])
        # 只接受组成完整的 Skill 或 Tool 相对路径；宿主、开发和任意路径均不能写。
        match = re.fullmatch(r"(skills)/([a-z][a-z0-9_]{0,63})\.md|(tools)/([a-z][a-z0-9_]{0,63})\.json", path)
        # 检查 `not match or operation not in {'write', 'delete'}`，满足该条件才走这个分支。
        if not match or operation not in {"write", "delete"}:
            # 设置后续运行要使用的固定文本，将结果交回调用方。
            return "Only candidate prompt.md, skills/<name>.md and tools/<name>.json are editable"
        # 根据 `match[1]` 选择本步使用的值，保存为`kind`。
        kind = "skill" if match[1] else "tool"
        # 按 `match[2] or match[4]` 计算，保存为`name`。
        name = match[2] or match[4]
        # 按 `path in self.tree()` 计算，保存为`exists`。
        exists = path in self.tree()
        # 检查 `operation == 'delete'`，满足该条件才走这个分支。
        if operation == "delete":
            # 调用 `self.edit` 处理本步数据，将结果交回调用方。
            return self.edit([{"kind": kind, "name": name, "op": "delete"}])
        # 已存在的文件转成 modify，新文件转成 add。
        edit = {"kind": kind, "name": name, "op": "modify" if exists else "add", "text": content}
        # 检查 `kind == 'tool'`，满足该条件才走这个分支。
        if kind == "tool":
            # 把可能失败的操作放入显式异常处理范围。
            try:
                # 对 Tool 文件解析 JSON，分别提取工具描述和 Python 源码。
                data = json.loads(content)
                # 调用 `edit.update` 处理本步数据。
                edit.update(text=data["source"], description=data["description"])
            # 捕获 `(ValueError, TypeError, KeyError)`，进入本地错误处理。
            except (ValueError, TypeError, KeyError):
                # 设置后续运行要使用的固定文本，将结果交回调用方。
                return "Tool file must be a JSON object with description and Python source strings"
        # 调用 `self.edit` 处理本步数据，将结果交回调用方。
        return self.edit([edit])

    # 构建 Minimal 专用的五个工具，不继承原始工作台的其他模型入口。
    def tools(self):
        # 封装 `list_files` 对应的职责；输入为 `prefix`。
        def list_files(prefix: str = "") -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """List virtual paths; host and development paths are read only."""
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json([path for path in self.tree() if path.startswith(prefix)])

        # 分段读取一个已知虚拟文件，避免大文件占满上下文。
        def read_file(path: str, offset: int = 0) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Read a virtual file by its listed path, at a character offset."""
            # 按键读取数据，缺失时采用默认值，保存为供输出、解析或归档的文本。
            text = self.tree().get(path)
            # 检查 `text is None or offset < 0`，满足该条件才走这个分支。
            if text is None or offset < 0:
                # 返回从指定位置起最多 1600 字符；有剩余内容时附下一段偏移。
                return "Unknown file or offset"
            # 序列化并限制模型看到的正文长度，将结果交回调用方。
            return limited_json({"text": text[offset:offset + 1600],
                                 # 填充 `next`，让后续环节可以按名读取。
                                 "next": offset + 1600 if len(text) > offset + 1600 else None})

        # 封装 `edit_file` 对应的职责；输入为 本次读取或写入的路径、`content`、`operation`。
        def edit_file(path: str, content: str = "", operation: str = "write") -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Write or delete a candidate file; append is available for prompt.md. Tool JSON has description and source."""
            # 调用 `self.write` 处理本步数据，将结果交回调用方。
            return self.write(path, content, operation)

        # 共用一个测试入口：开发题与工具容器自测按路径前缀分流。
        def test(target: str, payload: dict | None = None, expected: object = None) -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Run one development case by its virtual path, or a Docker self-test for a named tools/ file."""
            # 检查 `target.startswith('development/') and target.endswith('.json')`，满足该条件才走这个分支。
            if target.startswith("development/") and target.endswith(".json"):
                # 调用 `self.dev_case` 处理本步数据，将结果交回调用方。
                return self.dev_case(target.removeprefix("development/").removesuffix(".json"))
            # 检查 `target.startswith('tools/') and target.endswith('.json') and (payload is not None)`，满足该条件才走这个分支。
            if target.startswith("tools/") and target.endswith(".json") and payload is not None:
                # 调用 `self.test_tool` 处理本步数据，将结果交回调用方。
                return self.test_tool(target.removeprefix("tools/").removesuffix(".json"), payload, expected)
            # 设置后续运行要使用的固定文本，将结果交回调用方。
            return "Supply a listed development path, or a candidate Tool path with payload and expected"

        # 转发到共享提交门，不能跳过候选安全和自测检查。
        def submit() -> str:
            # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
            """Submit the exact current candidate for independent validation."""
            # 调用 `self.submit` 处理本步数据，将结果交回调用方。
            return self.submit()

        # 逐项转换输入并收集结果，将结果交回调用方。
        return [StructuredTool.from_function(func) for func in
                # 在当前多行表达式中加入 `(list_files, read_file, edit_file, test, submit)]`。
                (list_files, read_file, edit_file, test, submit)]
