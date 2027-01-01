import asyncio
import logging

from examples.code_review.config import (
    FALLBACK_EXCEPTIONS,
    create_fallback_models,
    create_model,
    create_rate_limiter,
)
from examples.code_review.prompts import SUPERVISOR_PROMPT
from examples.code_review.subagents import create_subagents
from langchain_core.messages import HumanMessage

from agent_foundation import (
    create_agent,
    create_initial_state,
)


async def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | %(message)s"),
    )

    # 创建共享请求限流器
    rate_limiter = create_rate_limiter()

    # 创建主模型
    model = create_model(
        rate_limiter=rate_limiter,
    )

    # 主子 Agent 共享主备模型和限流器
    fallback_models = create_fallback_models(rate_limiter=rate_limiter)
    subagents = create_subagents(model, fallback_models=fallback_models)

    agent = create_agent(
        model=model,
        fallback_models=fallback_models,
        fallback_exceptions=FALLBACK_EXCEPTIONS,
        system_prompt=SUPERVISOR_PROMPT,
        subagents=subagents,
        enable_logging=True,
        enable_planning=True,
        enable_offloading=True,
        max_model_calls=30,
        max_context_tokens=16000,
        max_tool_tokens=4000,
    )

    state = create_initial_state(
        [HumanMessage(content=("执行完整的前后端代码架构及安全审查，并输出审查报告。"))]
    )

    result = await agent.ainvoke(state)

    print("\n" + "=" * 60)
    print("执行状态：", result["status"])
    print("主 Agent 模型调用次数：", result["iteration"])

    print("\n任务计划：")

    for todo in result.get("todos", []):
        print(f"[{todo['status']}] {todo['content']}")

    print("\n最终结果：")

    if result["status"] == "completed":
        print(result["messages"][-1].content)

    else:
        print(result["error"])


if __name__ == "__main__":
    asyncio.run(main())
