# 根据统一配置实例化模型，不在业务代码里绑定某个提供方。
"""模型层：连接火山方舟上的 DeepSeek 模型。

用法：
    from ettj.models import get_model

    model = get_model()          # 用 .env 里配置的模型
    model.invoke("你好")
"""

import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# 读取项目根目录的 .env 文件
load_dotenv(override=True)

# 从 .env 里取出配置
VOLCENGINE_API_KEY = os.getenv("VOLCENGINE_API_KEY")
# 从当前进程环境读取配置，保存为`VOLCENGINE_BASE_URL`。
VOLCENGINE_BASE_URL = os.getenv("VOLCENGINE_BASE_URL")
# 从当前进程环境读取配置，保存为`MODEL_ID`。
MODEL_ID = os.getenv("MODEL")
# 从当前进程环境读取配置，保存为`MAX_TOKENS`。
MAX_TOKENS = os.getenv("MAX_TOKENS")
# 深度思考开关：enabled / disabled。方舟的 economic 版默认开启，关掉能省很多输出 token
THINKING = os.getenv("THINKING", "disabled").strip().lower()


# 取得本轮使用的模型；输入为 `model_id`、`temperature`。
def get_model(model_id=None, temperature=None):
    # 保留原文档字符串；它也可能被工具接口用作模型可见说明。
    """创建一个模型对象。

    model_id 传了就优先用它，否则用 .env 里的 MODEL。
    """
    # 调用 `init_chat_model` 处理本步数据，将结果交回调用方。
    return init_chat_model(
        model="openai:" + (model_id or MODEL_ID),
        temperature=temperature,
        api_key=VOLCENGINE_API_KEY,
        base_url=VOLCENGINE_BASE_URL,
        max_tokens=int(MAX_TOKENS) if MAX_TOKENS else 4096,
        # 方舟的 thinking 是请求体里的顶层字段，必须走 extra_body 才能发出去；
        # 直接当关键字参数传（thinking=...）会被 LangChain 塞进 model_kwargs 并报警告
        extra_body={"thinking": {"type": THINKING}},
    )
