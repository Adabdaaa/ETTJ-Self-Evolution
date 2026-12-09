# 用最小请求检查模型提供方是否能响应。
"""试跑脚本：直接运行本文件即可（PyCharm 右键 Run，或 python scripts/try_llm.py）。"""

import sys
from pathlib import Path

# 直接运行本文件时，把项目根目录放进 sys.path，才能 import ettj
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ettj.models import get_model


# 脚本入口：集中读取参数、执行操作并给出运行结果。
def main() -> None:
    model = get_model()  # 用 .env 里配置的模型
    reply = model.invoke("你好")
    # 将这一步的状态输出到终端。
    print(reply.content)


# 仅直接运行脚本时执行入口；模块被导入时不启动。
if __name__ == "__main__":
    # 调用 `main` 处理本步数据。
    main()
