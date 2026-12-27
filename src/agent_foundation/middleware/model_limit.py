from agent_foundation.core.state import AgentState
from agent_foundation.middleware.base_interface import AgentMiddleware


class ModelLimitMiddleware(AgentMiddleware):
    def __init__(
        self,
        max_calls: int = 30,
    ) -> None:

        if max_calls <= 0:
            raise ValueError("最大调用次数必须大于 0")

        self._max_calls = max_calls

    async def before_model(
        self,
        state: AgentState,
    ) -> None:

        if state["iteration"] >= self._max_calls:
            raise RuntimeError("超过最大模型调用次数")
