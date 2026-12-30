from typing import Literal, TypedDict

from agent_foundation.core.state import AgentState
from agent_foundation.core.tool_executor import ToolLike
from agent_foundation.middleware.base_interface import AgentMiddleware


class TodoInput(TypedDict):
    content: str
    status: Literal[
        "pending",
        "in_progress",
        "completed",
    ]


class PlanningMiddleware(AgentMiddleware):
    def get_system_prompt(self) -> str:
        return """
        ## 任务规划规范
        对于复杂任务：
        1. 使用 write_todos 创建任务计划。
        2. 根据任务计划逐步执行。
        3. 开始任务时更新为 in_progress。
        4. 完成任务时更新为 completed。
        5. 每次更新提交完整任务列表。
        6. 未完成的任务不得标记为 completed。
        简单任务可以直接执行。
        """

    def get_tools(
        self,
        state: AgentState,
    ) -> list[ToolLike]:

        def write_todos(
            todos: list[TodoInput],
        ) -> str:
            """创建或更新完整的任务计划。"""

            extensions = state.setdefault("extensions", {})
            planning_state = extensions.setdefault("planning", {})

            if not isinstance(planning_state, dict):
                raise RuntimeError("Planning middleware state is invalid")

            planning_state["todos"] = [
                {
                    "content": todo["content"],
                    "status": todo["status"],
                }
                for todo in todos
            ]

            return "任务计划已更新"

        return [write_todos]
