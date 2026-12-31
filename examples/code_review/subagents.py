from collections.abc import Sequence

from examples.code_review.config import FALLBACK_EXCEPTIONS
from examples.code_review.tools import (
    get_backend_diff,
    get_backend_rules,
    get_frontend_diff,
    get_frontend_rules,
    get_security_rules,
)
from langchain_core.language_models import BaseChatModel

from agent_foundation import (
    SubagentSpec,
    create_agent,
)


def create_subagents(
    model: BaseChatModel,
    *,
    fallback_models: Sequence[BaseChatModel] = (),
) -> dict[str, SubagentSpec]:

    common_prompt = """
必须通过工具获取代码及规则。
仅输出具有明确证据的问题。
证据不足时标记为需要人工验证。
使用简体中文输出。
"""

    return {
        "frontend_reviewer": SubagentSpec(
            description="负责前端代码架构审查",
            agent=create_agent(
                model=model,
                fallback_models=fallback_models,
                fallback_exceptions=FALLBACK_EXCEPTIONS,
                tools=[
                    get_frontend_diff,
                    get_frontend_rules,
                ],
                system_prompt=("你是前端架构审查专家。\n" + common_prompt),
                enable_logging=True,
                enable_offloading=True,
            ),
        ),
        "backend_reviewer": SubagentSpec(
            description="负责后端代码架构审查",
            agent=create_agent(
                model=model,
                fallback_models=fallback_models,
                fallback_exceptions=FALLBACK_EXCEPTIONS,
                tools=[
                    get_backend_diff,
                    get_backend_rules,
                ],
                system_prompt=("你是后端架构审查专家。\n" + common_prompt),
                enable_logging=True,
                enable_offloading=True,
            ),
        ),
        "frontend_security": SubagentSpec(
            description="负责前端代码安全审查",
            agent=create_agent(
                model=model,
                fallback_models=fallback_models,
                fallback_exceptions=FALLBACK_EXCEPTIONS,
                tools=[
                    get_frontend_diff,
                    get_security_rules,
                ],
                system_prompt=("你是前端安全审查专家。\n" + common_prompt),
                enable_logging=True,
                enable_offloading=True,
            ),
        ),
        "backend_security": SubagentSpec(
            description="负责后端代码安全审查",
            agent=create_agent(
                model=model,
                fallback_models=fallback_models,
                fallback_exceptions=FALLBACK_EXCEPTIONS,
                tools=[
                    get_backend_diff,
                    get_security_rules,
                ],
                system_prompt=("你是后端安全审查专家。\n" + common_prompt),
                enable_logging=True,
                enable_offloading=True,
            ),
        ),
    }
