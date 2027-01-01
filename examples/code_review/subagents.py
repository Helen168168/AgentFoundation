from collections.abc import Sequence

from examples.code_review.config import FALLBACK_EXCEPTIONS
from examples.code_review.prompts import (
    BACKEND_ARCHITECTURE_PROMPT,
    BACKEND_SECURITY_PROMPT,
    FRONTEND_ARCHITECTURE_PROMPT,
    FRONTEND_SECURITY_PROMPT,
)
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
                system_prompt=FRONTEND_ARCHITECTURE_PROMPT,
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
                system_prompt=BACKEND_ARCHITECTURE_PROMPT,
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
                system_prompt=FRONTEND_SECURITY_PROMPT,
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
                system_prompt=BACKEND_SECURITY_PROMPT,
                enable_logging=True,
                enable_offloading=True,
            ),
        ),
    }
