class AgentError(Exception):
    """AgentFoundation 基础异常。"""


class MaxModelCallsExceededError(AgentError):
    """模型调用次数超限。"""


class ContextBudgetError(AgentError):
    """Unable to prepare a safe model input within budget."""
