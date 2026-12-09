"""Execute generated data transformations under an externally managed Docker daemon."""

import json
import subprocess
from threading import Thread
from uuid import uuid4

from langchain_core.tools import StructuredTool

RUNNER = """
import json, sys
request = json.load(sys.stdin)
namespace = {}
exec(compile(request["source"], "<candidate>", "exec"), namespace)
result = namespace["run"](request["payload"])
print(json.dumps(result, ensure_ascii=False, allow_nan=False))
"""
LIMIT = 16_384


class ToolContainer:
    def __init__(self, image):
        # Resolve a local image to its immutable ID so every candidate uses the same environment.
        checked = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            check=True, capture_output=True, text=True, timeout=15,
        )
        self.image = checked.stdout.strip()

    def invoke(self, source, payload):
        request = json.dumps({"source": source, "payload": payload}).encode()
        if len(request) > 65_536:
            raise ValueError("Tool input exceeds the request limit")
        name = f"ettj-tool-{uuid4().hex}"
        command = [
            "docker", "run", "--name", name, "--pull", "never", "--network", "none",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--log-driver", "none", "--pids-limit", "32", "--memory", "128m",
            "--memory-swap", "128m", "--cpus", "0.5", "--user", "65534:65534", "-i",
            "--entrypoint", "python", self.image, "-I", "-B", "-c", RUNNER,
        ]
        output = bytearray()
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as process:
            def read_output():
                output.extend(process.stdout.read(LIMIT + 1))
                if len(output) > LIMIT:
                    process.kill()

            def write_input():
                try:
                    with process.stdin:
                        process.stdin.write(request)
                except OSError:
                    pass

            reader = Thread(target=read_output, daemon=True)
            writer = Thread(target=write_input, daemon=True)
            reader.start()
            writer.start()
            try:
                process.wait(timeout=12)
                reader.join(timeout=2)
                if reader.is_alive() or process.returncode or len(output) > LIMIT:
                    raise ValueError("Tool container failed or exceeded its output limit")
                return json.loads(output)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                raise ValueError("Tool exceeded its execution time limit") from exc
            finally:
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=15, check=False)
                writer.join(timeout=2)

    def tool(self, name, description, source):
        def transform(payload: dict) -> str:
            try:
                return json.dumps(self.invoke(source, payload), ensure_ascii=False)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                return f"Tool error: {exc}"

        return StructuredTool.from_function(transform, name=name, description=description)
