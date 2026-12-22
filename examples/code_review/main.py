import asyncio
import os

from examples.code_review.tools import (
    get_architecture_rules,
    get_git_diff,
)
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from agent_foundation import (
    create_agent,
    create_initial_state,
)


async def main() -> None:

    # 1. 创建模型
    model = ChatOpenAI(
        model=os.environ["OPENROUTER_MODEL"],
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )

    # 2. 创建 Agent
    agent = create_agent(
        model=model,
        tools=[
            get_git_diff,
            get_architecture_rules,
        ],
        system_prompt="""
        你是一名代码架构审查专家。

        执行任务时：
        1. 获取代码变更。
        2. 获取架构设计规范。
        3. 根据规范审查代码。
        4. 输出具体问题及修改建议。

        必须基于实际工具返回的数据进行审查。
        不得编造问题。
        使用简体中文输出。
        """,
        max_model_calls=10,
    )

    # 3. 初始化状态
    state = create_initial_state(
        messages=[HumanMessage(content="请检查当前代码是否符合架构规范。")]
    )

    # 4. 执行 Agent
    result = await agent.ainvoke(state)

    # 5. 输出执行结果
    print("=" * 60)
    print("执行状态：", result["status"])
    print("模型调用次数：", result["iteration"])
    print("=" * 60)

    if result["status"] == "completed":
        print(result["messages"][-1].content)
    else:
        print("执行失败：", result["error"])


if __name__ == "__main__":
    asyncio.run(main())
