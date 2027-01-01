import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NotRequired, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from agent_foundation.core.state import (
    AgentState,
    create_initial_state,
)
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware

if TYPE_CHECKING:
    from agent_foundation.core.runtime import AgentRuntime


class SubagentConfig(TypedDict):
    """Declarative child configuration resolved by create_agent."""

    name: str
    description: str
    system_prompt: str
    tools: NotRequired[Sequence[ToolLike]]
    model: NotRequired[BaseChatModel]
    max_model_calls: NotRequired[int]
    middlewares: NotRequired[Sequence[AgentMiddleware]]


@dataclass(frozen=True)
class SubagentSpec:
    """子 Agent 注册信息。"""

    description: str
    agent: "AgentRuntime"


class SubagentMiddleware(AgentMiddleware):
    def __init__(
        self,
        subagents: Mapping[str, SubagentSpec],
    ) -> None:

        self._subagents = dict(subagents)

    def get_system_prompt(self) -> str:

        descriptions = "\n".join(
            f"- {name}: {spec.description}" for name, spec in self._subagents.items()
        )

        return f"""
        ## 子 Agent 协作

        可用子 Agent：

        {descriptions}

        使用 task 工具委派专业任务。

        要求：
        1. 根据任务职责选择合适的子 Agent。
        2. 提供完整、明确的任务描述。
        3. 子 Agent 拥有独立运行上下文。
        4. 收集子 Agent 执行结果。
        5. 不得将失败结果视为成功。
        6. 根据实际结果完成最终汇总。
        """

    def get_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:

        async def task(
            subagent_type: str,
            description: str,
        ) -> str:
            """将专业任务委派给指定的子 Agent。"""

            if subagent_type not in self._subagents:
                raise ValueError(f"子 Agent 不存在：{subagent_type}")

            spec = self._subagents[subagent_type]

            subagent_state = create_initial_state(
                [
                    HumanMessage(
                        content=description,
                    )
                ]
            )

            result = await spec.agent.ainvoke(subagent_state)

            return json.dumps(
                {
                    "subagent": subagent_type,
                    "status": result["status"],
                    "iteration": result["iteration"],
                    "error": result["error"],
                    "result": (
                        result["messages"][-1].content if result["status"] == "completed" else None
                    ),
                },
                ensure_ascii=False,
                default=str,
            )

        return [task]
