"""Load immutable text components before starting a Runtime task."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class Harness:
    version: str
    prompt: str
    skills: Mapping[str, str]


def load_harness(directory: Path) -> Harness:
    prompt = (directory / "prompt.md").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Harness prompt is empty")
    skills = {
        file.parent.name: file.read_text(encoding="utf-8").strip()
        for file in sorted((directory / "skills").glob("*/SKILL.md"))
    }
    payload = json.dumps([prompt, skills], sort_keys=True, ensure_ascii=False)
    version = sha256(payload.encode("utf-8")).hexdigest()
    return Harness(version, prompt, MappingProxyType(skills))
