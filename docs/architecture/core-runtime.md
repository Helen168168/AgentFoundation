# Core runtime architecture

AgentFoundation separates provider integration, tool execution, invocation state, and loop
coordination. Applications construct the components through `create_agent`; no model name,
credential, or endpoint is embedded in the framework.

## Responsibilities

| Module | Responsibility |
| --- | --- |
| `models/model_adapter.py` | Bind normalized tools and expose sync/async chat-model calls. |
| `core/tool_executor.py` | Register tools, validate arguments, execute sync or async functions, and construct correlated `ToolMessage` values. |
| `core/state.py` | Hold one invocation's copied message history, model-call count, status, and error. |
| `core/runtime.py` | Run the model-tool loop, update state, handle model failures, and enforce termination. |
| `factory.py` | Assemble the adapter, executor, and runtime through dependency injection. |

## Execution flow

```mermaid
flowchart TD
    A[create isolated AgentState] --> B{model calls below limit?}
    B -- no --> L[mark max_model_calls_exceeded]
    B -- yes --> C[invoke model]
    C -- exception --> F[mark failed and preserve partial state]
    C --> D[append AIMessage and increment count]
    D --> E{tool calls present?}
    E -- no --> G[mark completed]
    E -- yes --> H[find and validate each tool]
    H --> I[execute sync or async tool]
    I --> J[build ToolMessage with original tool_call_id]
    J --> B
```

Unknown tools, invalid arguments, and tool exceptions become error `ToolMessage` values. This
keeps the loop observable and lets the model recover. A model invocation exception instead marks
the invocation failed because no valid assistant message exists to continue from.

Each `invoke` or `ainvoke` call creates a fresh `AgentState` and copies the caller's message list,
so counters and history never leak between executions of the same runtime.

## Public API

```python
agent = create_agent(model, tools=[some_tool], system_prompt="...", max_model_calls=10)
state = agent.invoke(messages)
# or: state = await agent.ainvoke(messages)
```

The runtime intentionally excludes planning, subagents, context management, and offloading.
