# AgentFoundation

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
- `docs/`：架构、设计、规范、决策和使用文档

当前仅提供包结构和开发工具配置，不包含 Agent 执行逻辑或中间件实现。
