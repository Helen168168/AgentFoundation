from langchain_core.prompts import ChatPromptTemplate

from .common import REVIEWER_RULES

SECURITY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是{role}。
依据安全规范审查{scope}代码的安全问题。

{common_rules}""",
        ),
    ]
).partial(common_rules=REVIEWER_RULES)

FRONTEND_SECURITY_PROMPT = SECURITY_PROMPT.partial(role="前端安全审查专家", scope="前端")
BACKEND_SECURITY_PROMPT = SECURITY_PROMPT.partial(role="后端安全审查专家", scope="后端")
