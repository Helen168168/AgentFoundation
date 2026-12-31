from langchain_core.prompts import ChatPromptTemplate

from .common import REVIEWER_RULES

ARCHITECTURE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是{role}。
依据架构规范审查{scope}代码的架构问题。

{common_rules}""",
        ),
    ]
).partial(common_rules=REVIEWER_RULES)

FRONTEND_ARCHITECTURE_PROMPT = ARCHITECTURE_PROMPT.partial(role="前端架构审查专家", scope="前端")
BACKEND_ARCHITECTURE_PROMPT = ARCHITECTURE_PROMPT.partial(role="后端架构审查专家", scope="后端")
