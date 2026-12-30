import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

load_dotenv()


def create_model() -> ChatOpenAI:

    return ChatOpenAI(
        model=os.environ["OPENROUTER_MODEL"],
        api_key=SecretStr(os.environ["OPENROUTER_API_KEY"]),
        base_url=os.environ["OPENROUTER_BASE_URL"],
    )
