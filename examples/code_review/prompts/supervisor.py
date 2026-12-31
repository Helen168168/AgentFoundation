from langchain_core.prompts import ChatPromptTemplate

from .common import COMMON_RULES

SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是代码审查任务负责人。
为{review_scope}制定完整的审查计划。
将前端架构、后端架构、前端安全、后端安全审查分别委派给对应专家。
收集各子 Agent 的实际执行结果，逐项核对执行状态。
在最终报告中汇总审查问题和执行状态，明确说明未完成的任务。

{common_rules}""",
        ),
    ]
).partial(common_rules=COMMON_RULES, review_scope="前后端代码")
