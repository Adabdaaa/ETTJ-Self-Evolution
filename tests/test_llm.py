# 验证模型接口的试跑脚本。
"""模型连通性冒烟脚本：直接运行本文件即可（python tests/test_llm.py）。"""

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
