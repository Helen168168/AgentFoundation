import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from langchain_openai import ChatOpenAI
from langsmith.utils import tracing_is_enabled
from pydantic import SecretStr

from agent_foundation.factory import create_agent


def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"{city}今天晴天，气温25摄氏度。"


def main() -> None:
    load_dotenv()

    # 1. 检查 LangSmith 配置
    print("========== LangSmith 配置 ==========")
    print("Tracing:", tracing_is_enabled())
    print("Project:", os.getenv("LANGSMITH_PROJECT"))
    print("API Key 已配置:", bool(os.getenv("LANGSMITH_API_KEY")))

    # 2. 初始化模型
    model = ChatOpenAI(
        model=os.environ["OPENROUTER_MODEL"],
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        base_url=os.environ["OPENROUTER_BASE_URL"],
        temperature=0,
    )

    # 3. 创建 Agent
    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="你是天气助手，必须通过工具查询天气。",
        max_model_calls=5,
        enable_logging=True,
        max_context_tokens=16000,
        max_output_tokens=2000,
    )

    # 4. 执行 Agent
    try:
        result = agent.invoke(
            [
                HumanMessage(content="帮我查询北京今天的天气。"),
            ]
        )

        print("\n========== Agent 执行结果 ==========")
        print("执行状态:", result.status)
        print("模型调用次数:", result.model_calls)
        print("异常信息:", result.error)
        print("最终回答:", result.messages[-1].content)

        # 5. 检查模型供应商返回的原始 Usage
        print("\n========== Token 使用情况 ==========")

        for message in result.messages:
            usage = getattr(message, "usage_metadata", None)

            if usage:
                print(usage)

    finally:
        # 等待后台 Trace 上传完成
        wait_for_all_tracers()

        print("\nTrace 上传等待结束，请检查 LangSmith 控制台。")


if __name__ == "__main__":
    main()
