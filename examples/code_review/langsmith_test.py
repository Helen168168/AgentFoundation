import asyncio

from langchain_core.messages.tool import ToolCall
from langchain_core.tools import tool

from agent_foundation.core.tool_executor import ToolExecutor


@tool(response_format="content_and_artifact")
def get_weather(city: str) -> tuple[str, dict[str, object]]:
    """查询指定城市的天气。"""

    return (
        f"{city}今天晴天，气温25摄氏度。",
        {
            "city": city,
            "temperature": 25,
            "humidity": 60,
            "wind_speed": 12,
        },
    )


async def main() -> None:
    executor = ToolExecutor(
        tools=[get_weather],
    )

    tool_call: ToolCall = {
        "name": "get_weather",
        "args": {"city": "北京"},
        "id": "call_001",
        "type": "tool_call",
    }

    result = await executor.execute(tool_call)

    print("完整工具消息：", result)
    print("模型可见内容：", result.content)
    print("应用原始数据：", result.artifact)
    print("工具调用ID：", result.tool_call_id)
    print("执行状态：", result.status)


if __name__ == "__main__":
    asyncio.run(main())
