# 加载文本 Harness 版本，让运行时可以选择独立于模型权重的提示词与技能。
"""Load immutable text components before starting a Runtime task."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
# 封装 `Harness` 对应的职责。
class Harness:
    # 声明当前 Harness 版本的类型。
    version: str
    # 声明准备交给模型的提示词的类型。
    prompt: str
    # 声明`skills`的类型。
    skills: Mapping[str, str]


# 加载`harness`；输入为 `directory`。
def load_harness(directory: Path) -> Harness:
    # 调用 `(directory / 'prompt.md').read_text(encoding='utf-8').strip` 处理本步数据，保存为准备交给模型的提示词。
    prompt = (directory / "prompt.md").read_text(encoding="utf-8").strip()
    # 检查 `not prompt`，满足该条件才走这个分支。
    if not prompt:
        # 抛出 `ValueError('Harness prompt is empty')`，阻止无效输入继续进入后续流程。
        raise ValueError("Harness prompt is empty")
    # 按记录的标识重建索引，保存为`skills`。
    skills = {
        file.parent.name: file.read_text(encoding="utf-8").strip()
        for file in sorted((directory / "skills").glob("*/SKILL.md"))
    }
    # 将对象序列化为 JSON 文本，保存为运行时传给候选工具的 JSON 数据。
    payload = json.dumps([prompt, skills], sort_keys=True, ensure_ascii=False)
    # 调用 `sha256(payload.encode('utf-8')).hexdigest` 处理本步数据，保存为当前 Harness 版本。
    version = sha256(payload.encode("utf-8")).hexdigest()
    # 调用 `Harness` 处理本步数据，将结果交回调用方。
    return Harness(version, prompt, MappingProxyType(skills))
