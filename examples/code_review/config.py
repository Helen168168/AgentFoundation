import os

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, InternalServerError, RateLimitError
from pydantic import SecretStr

load_dotenv()

FALLBACK_EXCEPTIONS = (APIConnectionError, InternalServerError, RateLimitError)


def create_rate_limiter() -> InMemoryRateLimiter | None:
    """创建模型请求限流器。"""

    requests_per_second = float(os.getenv("MODEL_REQUESTS_PER_SECOND", "0"))

    if requests_per_second <= 0:
        return None

    return InMemoryRateLimiter(
        requests_per_second=requests_per_second,
        check_every_n_seconds=0.1,
        max_bucket_size=int(os.getenv("MODEL_MAX_BUCKET_SIZE", "5")),
    )


def create_model(
    model_name: str | None = None,
    rate_limiter: InMemoryRateLimiter | None = None,
) -> ChatOpenAI:
    """创建模型实例。"""

    return ChatOpenAI(
        model=model_name or os.environ["OPENROUTER_MODEL"],
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        base_url=os.environ["OPENROUTER_BASE_URL"],
        max_retries=0,
        rate_limiter=rate_limiter,
    )


def create_fallback_models(
    rate_limiter: InMemoryRateLimiter | None = None,
) -> list[ChatOpenAI]:
    """创建备用模型列表。"""

    model_names = os.getenv(
        "OPENROUTER_FALLBACK_MODELS",
        "",
    )

    return [
        create_model(
            model_name=name.strip(),
            rate_limiter=rate_limiter,
        )
        for name in model_names.split(",")
        if name.strip()
    ]


def get_max_attempts() -> int:
    """获取模型最大尝试次数。"""

    return int(os.getenv("MODEL_MAX_ATTEMPTS", "1"))
