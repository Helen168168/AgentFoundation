# AgentFoundation

## Publishing

Allow the GitHub environment `pypi` to deploy from branch `main` and tags `v*`.
Register a PyPI pending publisher for `agent-foundation` using
`Helen168168/AgentFoundation`, workflow `quality.yml`, environment `pypi`.
Restrict release tag creation to trusted maintainers.

Keep `develop` after merging. Repository rules must allow the release job
to push fast-forward updates to both branches and create version tags.
Merge a same-repository PR from `develop` into `main` using a merge commit.
For squash merges, use a Conventional Commit title and message.
Direct branch pushes only run checks.

After checks pass, Commitizen reads commits since the current version tag.
`fix:` bumps patch, `feat:` bumps minor and breaking changes bump major.
Documentation-only changes skip publication. The workflow updates the
version, lockfile and changelog, checks the wheel, then pushes the release
commit and tag atomically. The same run publishes to PyPI and merges the
release back into `develop`. Wait for completion before merging another PR.

If publication fails after tagging, rerun the failed jobs. If only sync fails,
merge the published tag into `develop` manually. Never move published tags.
For manual recovery, pushing a new tag matching `v` plus `uv version --short`
on an unpublished version runs checks and publication without a bump or sync.

## Subagents

```python
from agent_foundation import SubagentConfig, create_agent

reviewers: list[SubagentConfig] = [
    {"name": "reviewer", "description": "Code review", "system_prompt": "Review code."}
]
agent = create_agent(model=model, subagents=reviewers)
```

Children inherit the model and model call limit unless overridden. Each child
has its own messages, tools and middleware. Names must be unique and nonblank.
The existing mapping of names to prebuilt `SubagentSpec` objects remains supported.

## System prompt templates

Plain strings keep literal braces. For dynamic instructions, use a trusted
`ChatPromptTemplate` containing only text system messages.

```python
from agent_foundation import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([("system", "Review {language} code.")])
agent = create_agent(model, system_prompt=prompt)
result = agent.invoke(
    [HumanMessage(content="Check the API changes.")],
    prompt_variables={"language": "Python"},
)
```

Use trusted configuration for `prompt_variables`. Keep user input in
`HumanMessage`. The same keyword works with `ainvoke` and `abatch`. All tasks
in one batch share the supplied variables. Each execution renders once and
includes middleware instructions in the input budget.

## Batch execution

Inside an async function, pass one message list or initial state per task.

```python
from langchain_core.messages import HumanMessage

results = await agent.abatch(
    [[HumanMessage(content=text)] for text in ("Review API", "Review UI")],
    max_concurrency=2,
    return_exceptions=True,
)
```

Results follow input order. Errors handled by `ainvoke` remain failed states.
By default an exception escaping `ainvoke` (such as `ContextBudgetError`)
propagates and other tasks may continue. Set `return_exceptions=True` to
collect such exceptions in their input positions. Omit `max_concurrency`
for no explicit batch limit. Use concurrency-safe tools and middleware.

## Optional fallback models

Pass ordered chat models via `create_agent(model, fallback_models=[backup])`.
Each round starts with the primary. By default only `TimeoutError` and
`ConnectionError` trigger failover. Set `fallback_exceptions` for your SDK.
The code review example reads comma-separated `OPENROUTER_FALLBACK_MODELS`
(empty disables failover) and handles SDK connection, rate limit and server
errors. All candidates receive the same messages and tool definitions.
Choose compatible models and configure a shared safe input limit when profiles
are missing or tokenizers differ. Each round counts once toward `max_model_calls`,
even when it sends multiple requests.

## Model context and LangSmith

Every model call checks the system prompt, full conversation and tool definitions.
Set `max_context_tokens` to the model window and reserve `max_output_tokens` for
the response. Both the optional `max_input_tokens` and the model profile's
`max_input_tokens` cap input when present. The profile never increases the
configured window or changes the output reservation. Estimates use LangChain's
OpenAI-format message and tool conversions with the configured tokenizer.
If the estimate
exceeds the budget, both `invoke` and `ainvoke` raise `ContextBudgetError` before
calling the model. User messages and conversation history remain unchanged.

Use `TokenCounter.estimate_input(messages, tools)` for approximate input size.
The runtime reserves output space separately. Provider templates and media may
change the actual size. The former `estimate`, `extract_usage`, `aggregate`,
`TokenUsage` and state `usage` field have been removed. Original AI messages
retain provider metadata. Use LangSmith for cross-call totals and costs.

Export the settings in `.env.example` before constructing models (the runtime
does not load files). Review [privacy and Gateway policies](docs/architecture/core-runtime.md#langsmith)
before enabling tracing or routing. These switches are independent.

`create_agent` and `StorageMiddleware` accept a keyword-only `tokenizer`.
Both retain the previous `cl100k_base` budget estimate when omitted. Inject the
target model's tokenizer when its encoding differs.

## Core runtime

`create_agent` accepts an externally constructed chat model plus synchronous or asynchronous
tools. It returns an isolated runtime with explicit completion, failure, and model-call-limit
states; the framework does not embed model names, credentials, or endpoints.

```python
from agent_foundation import create_agent

agent = create_agent(model, tools=[my_tool], max_model_calls=10)
result = agent.invoke(messages)
```

See [`docs/architecture/core-runtime.md`](docs/architecture/core-runtime.md) for the module design
and execution flow, and [`examples/code_review/`](examples/code_review/) for a minimal example.

The [review prompts](examples/code_review/prompts/) share evidence and language rules.
Architecture and security templates bind each reviewer's role and scope with `partial()`.
The supervisor defaults to frontend and backend code. To narrow its scope, pass trusted
configuration such as `prompt_variables={"review_scope": "订单模块"}` to `ainvoke`.
Keep the task in a `HumanMessage` and retrieve diffs through the reviewer tools.

AgentFoundation 是一套模块化、可扩展、可复用的通用 Agent 基础架构。项目当前处于工程基础设施阶段，通用框架与具体业务逻辑保持分离。

## 环境要求

- Python 3.12
- uv

## 开始使用

```powershell
uv sync --all-groups
uv run python -c "import agent_foundation"
```

## 开发检查

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=agent_foundation --cov-report=term-missing
uv build
```

安装轻量级本地 Git Hooks：

```powershell
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

完整开发流程与规范见 [`docs/standards/`](docs/standards/)。

## 目录说明

- `src/agent_foundation/`：通用框架包
- `examples/`：独立业务示例
- `tests/unit/`：单元测试
- `tests/integration/`：集成测试
- `docs/`：架构说明和开发规范

当前仅提供包结构和开发工具配置，不包含 Agent 执行逻辑或中间件实现。
