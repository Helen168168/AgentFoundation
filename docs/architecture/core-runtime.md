# AgentFoundation 代码分层逻辑说明

本文说明 `src/agent_foundation` 下代码的组织方式、模块职责、执行流程、依赖方向及新增功能时的落位原则。

## 1. 总体结构

AgentFoundation 按照核心执行、模型接入、中间件扩展等职责分层，通过统一运行时调度各组件完成 Agent 任务。

```text
src/agent_foundation/
├── __init__.py
├── factory.py                 # Agent 创建与依赖组装
├── core/                      # 核心执行层
│   ├── runtime.py             # Agent 运行时
│   ├── state.py               # 执行状态管理
│   ├── tool_executor.py       # 工具注册与执行
│   └── exceptions.py          # 框架异常定义
├── models/                    # 模型接入层
│   ├── model_adapter.py       # 模型适配与调用
│   └── token_counter.py       # Token 预估、输入预算及执行追踪
└── middleware/                # 能力扩展层
    ├── base_interface.py      # 中间件接口定义
    ├── manager.py             # 中间件生命周期管理
    ├── storage.py             # 内容卸载、存储及回读
    ├── logging.py             # 执行日志
    ├── model_limit.py         # 模型调用次数限制
    ├── planning.py            # 任务规划
    └── subagent.py            # 子 Agent 协作
```


## 2. 各层职责

### 2.1 Factory 构建层

`factory.py` 负责 Agent 实例创建和依赖组装，主要完成：

1. 接收外部模型、业务工具及系统提示词。
2. 配置模型调用次数和上下文容量限制。
3. 根据配置启用内置中间件。
4. 注册自定义中间件及子 Agent。
5. 创建并返回 `AgentRuntime` 实例。

Factory 不参与具体任务执行及业务逻辑处理。

### 2.2 Runtime 核心执行层

`core/runtime.py` 是 Agent 的统一执行入口，负责：

- 初始化独立的执行状态。
- 收集工具及组装系统提示词。
- 调度中间件生命周期。
- 管理 Agent Loop。
- 调度模型输入准备、模型调用及工具执行。
- 更新消息历史。
- 控制执行次数及终止条件。
- 处理执行异常及资源清理。

Runtime 的 `invoke()` 和 `abatch()` 共用 `ainvoke()` 的异步核心执行流程。

`system_prompt` 接受原样保留的字符串或 LangChain 的 `ChatPromptTemplate`。三个入口都可通过 `prompt_variables` 传入可信配置，同一批任务共享这组变量。用户输入应保留在 `HumanMessage` 中。每次执行在 `before_agent` 前渲染一次模板，仅允许文本系统消息。中间件提示词按原顺序追加，不做变量替换。合并结果参与每轮完整输入预算检查，不写入消息历史。缺少变量或消息类型不合法时，执行返回失败状态。

`abatch()` 通过 LangChain 的 `RunnableLambda.abatch` 按输入顺序返回结果。`max_concurrency` 限制同时执行的任务数，默认不额外限制。每项独立创建执行状态、中间件管理器及追踪记录。工具和中间件实例可以共享，任务数据应保存在执行状态中。已处理的错误仍返回失败状态。未处理的异常默认向外传播，其他任务可能继续执行。开启 `return_exceptions` 后，异常保留在对应的结果位置。

Token 计算、容量检查、文件存储、模型协议适配及追踪实现应封装在各自模块中，避免 Runtime 承担过多具体实现。

### 2.3 State 状态管理层

`core/state.py` 定义单次 Agent 执行所需的数据结构。

| 字段 | 职责 |
| --- | --- |
| `messages` | 保存当前执行的消息历史 |
| `iteration` | 记录模型调用轮数，同一轮内切换备用模型不额外计数 |
| `status` | 记录当前执行状态 |
| `error` | 保存执行异常信息 |
| `extensions` | 保存中间件扩展状态 |

每次执行创建独立的 `AgentState`。任务规划、工具结果卸载等扩展数据统一通过 `extensions` 管理，避免不同任务之间共享运行状态。

### 2.4 ToolExecutor 工具执行层

`core/tool_executor.py` 负责工具的统一注册和执行，主要完成：

- 普通 Python 函数与 LangChain 工具的统一适配。
- 工具注册、名称检查及查询。
- 工具调用参数校验。
- 同步及异步工具执行。
- 工具异常处理。
- 构建标准 `ToolMessage` 并保留 `tool_call_id`。

Runtime 控制工具调用时机及执行顺序，ToolExecutor 负责完成具体工具调用。

### 2.5 ModelAdapter 模型接入层

`models/model_adapter.py` 统一封装 LangChain 模型调用接口，负责模型工具绑定、异步模型调用、响应类型校验及标准 `AIMessage` 返回。

可通过 `fallback_models` 注入有序备用模型，默认关闭。所有已知的模型输入上限共同约束预算。首次通过输入检查后，各候选模型绑定同一组工具，再通过 `with_fallbacks` 组装。调用对象仅在本次执行中复用。每轮从主模型开始，仅在模型调用抛出 `fallback_exceptions` 指定的异常时切换。工具和中间件不参与切换。

模型名称、API Key、供应商地址及模型参数由外部应用配置。框架通过 `BaseChatModel` 接入不同模型供应商，避免核心执行逻辑依赖特定模型。

### 2.6 Token 管理与追踪层

`models/token_counter.py` 负责模型调用前的输入容量保护及 LangSmith 执行追踪。

创建 Runtime 时，ModelAdapter 提供原生 ModelProfile。输入预算取上下文窗口扣除输出预留后的余额、用户输入上限和模型输入上限中的最小值。缺省上限不参与计算。模型最大输出能力不会自动成为输出预留。估算时使用 LangChain 的 OpenAI 格式消息和工具转换函数，再交给配置的分词器计数。实际模型请求仍使用原始消息和工具。

| 组件 | 职责 |
| --- | --- |
| `Tokenizer` | 定义统一文本编码接口 |
| `TiktokenTokenizer` | 提供默认 Tokenizer 实现 |
| `TokenCounter` | 计算文本、消息及工具定义的预估 Token |
| `InputTokenBudget` | 计算输入预算、组装模型输入、检查完整请求容量 |
| `execution_trace` | 管理 LangSmith Trace 生命周期及异常降级 |

模型输入预算计算规则如下：

```text
有效输入预算 = min(最大输入限制, 有效上下文窗口 - 输出预留)
```

未配置的可选限制不参与计算。

上下文窗口由 `max_context_tokens` 指定。每轮调用前，`InputTokenBudget` 在前置钩子执行后统一估算系统提示词、完整消息和工具定义的 Token 总数。等于预算时允许调用，超过预算时立即抛出 `ContextBudgetError`，不绑定工具、不增加模型调用次数。

实际 Token 使用量提取、累计、费用统计及趋势监控由 LangSmith 负责，框架内部不重复维护 TokenUsage 状态。

## 3. Middleware 中间件扩展层

中间件通过统一生命周期接口、工具注入及系统提示词扩展 Agent 能力。

### 3.1 中间件职责划分

| 中间件 | 职责 |
| --- | --- |
| `AgentMiddleware` | 定义中间件标准接口及生命周期钩子 |
| `MiddlewareManager` | 收集工具、组装提示词、调度生命周期及资源清理 |
| `StorageMiddleware` | 大型工具结果卸载、分页回读及临时文件清理 |
| `LoggingMiddleware` | 记录 Agent、模型及工具执行日志 |
| `ModelLimitMiddleware` | 可选，按状态中的 `iteration` 设置额外限制。`AgentRuntime` 已独立执行 `max_model_calls` 限制，工厂默认不注册此中间件 |
| `PlanningMiddleware` | 提供任务规划工具，维护任务列表及执行进度 |
| `SubagentMiddleware` | 注册子 Agent，提供任务委派及结果返回能力 |

### 3.2 中间件生命周期

| 接口 | 调用时机 |
| --- | --- |
| `get_tools()` | 注册中间件提供的工具 |
| `get_system_prompt()` | 组装系统提示词 |
| `before_agent()` | Agent 执行前 |
| `before_model()` | 模型调用前 |
| `after_model()` | 模型调用后 |
| `before_tool()` | 工具执行前 |
| `transform_tool_result()` | 工具结果写入消息历史前 |
| `after_tool()` | 工具执行后 |
| `after_agent()` | Agent 执行结束及资源清理 |

前置钩子按照注册顺序执行，后置钩子及工具结果转换按照逆序执行。

### 3.3 原始上下文保留

框架按原顺序保留用户消息及历史对话，不自动截断、摘要、改写或压缩。容量检查始终启用。

显式启用的 `StorageMiddleware` 只在新工具结果写入历史前处理大型结果，提供分页回读和临时文件清理。预算超限不会触发历史卸载。

## 4. Agent 核心执行流程

Agent 统一通过 `AgentRuntime` 执行，完整流程如下：

```text
创建 Agent
    ↓
初始化 AgentState
    ↓
开启执行追踪
    ↓
收集工具及组装系统提示词
    ↓
before_agent
    ↓
进入 Agent Loop
    ├── 检查模型调用次数
    ├── before_model
    ├── 模型输入预算检查
    ├── ModelAdapter 调用模型
    ├── 更新消息历史
    ├── after_model
    └── 判断是否存在工具调用
         ├── 否 → 结束循环
         └── 是
              ├── before_tool
              ├── ToolExecutor 执行工具
              ├── transform_tool_result
              ├── 更新消息历史
              ├── after_tool
              └── 返回 Agent Loop
    ↓
after_agent
    ↓
资源清理及追踪结束
    ↓
返回执行结果
```

子 Agent 同样通过独立的 AgentRuntime 执行，拥有独立的执行状态和消息上下文。

## 5. 外部基础设施与框架边界

| 组件 | 职责 |
| --- | --- |
| `AgentFoundation` | Agent 执行调度、状态管理、上下文保护及能力扩展 |
| `LangChain` | 模型接口、消息协议、工具定义、参数校验及模型供应商适配 |
| `LangSmith` | 执行追踪、实际 Token 统计、费用分析及运行监控 |
| `LangSmith Gateway` | 模型路由、请求速率限制、Token 速率限制及费用预算控制 |
| `tiktoken` | 模型调用前的文本编码及 Token 预估 |
| 业务应用 | 模型配置、业务工具、业务规则及任务输入输出 |

LangSmith Tracing 与 Gateway 独立配置。监控服务异常允许降级执行，经过 Gateway 的预算限制不得通过直接调用模型绕过。

单次请求上下文容量、模型调用次数、Token 速率及费用预算分别管理，不得混用。
