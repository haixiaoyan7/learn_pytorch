# LangChain 学习笔记

## 0. 定位

LangChain 提供 `create_agent`：一个最小的、可以高度配置的 agent harness。

- **Agent = Model + Harness**。harness 是循环之外的一切：prompt、工具、middleware。
- **harness 的职责**：在对的时间，给模型完成任务所需的对的上下文。
- `create_agent` 返回的是一张编译好的 **LangGraph** 图，所以持久化、暂停恢复、流式输出这些能力都直接可用。
- **Deep Agents** 构建在 LangChain 之上：文件系统、Memory、Skills、子 agent 本身都是 middleware，`create_deep_agent` 把它们预先组装好了。

基础部分用参数配置（`model`、`tools`、`system_prompt`），进阶能力用 middleware 添加。

## 1. 核心概念速查

| 概念 | 回答的问题 | 怎么传 / 在哪 | 运行中会变吗 | 会存档吗 |
|---|---|---|---|---|
| state | 这段对话进行到哪了 | 框架维护，各节点共享读写 | 会 | 会，按 thread 存 |
| context | 谁在调用、带着什么配置 | `context=...`，用 `context_schema` 定义 | 不会，只读 | 不会 |
| thread_id | 哪一段对话 | `config={"configurable": {"thread_id": ...}}` | 不会 | 它是存档的键 |
| checkpointer | 短期记忆存在哪 | `create_agent(checkpointer=...)` | — | 每一步自动存档 |
| store | 长期记忆存在哪 | `create_agent(store=...)` | 由你主动读写 | 跨 thread 保存 |

- 判断数据放 state 还是 context：**运行过程中会被改变、下次还要接着用的放 state；只是这次运行要用的配置放 context。**
- 安全相关的信息（用户 ID、凭证）由代码通过 context 传递，不作为工具参数让模型填写。
- `thread_id` 不等于用户 ID：一个用户可以有多个 thread。长期记忆通常以 context 里的 `user_id` 作为键。

## 2. Agent：`create_agent`

文档：[Agents](https://docs.langchain.com/oss/python/langchain/agents)

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """查询城市当前天气"""
    return f"{city}：小雨，12°C"

agent = create_agent(
    model="openai:gpt-5.5",
    tools=[get_weather],
    system_prompt="你是一个助手，回答简洁准确。",
)
result = agent.invoke({"messages": [{"role": "user", "content": "北京今天要带伞吗？"}]})
print(result["messages"][-1].content)
```

| 参数 | 作用 |
|---|---|
| `model` | `"厂商:模型"` 字符串，或已初始化的模型实例 |
| `tools` | Python 函数、`@tool` 工具或工具字典 |
| `system_prompt` | 字符串或 `SystemMessage`；需要动态变化时用 middleware |
| `response_format` | 结构化输出的 schema 或策略；结果在 `result["structured_response"]`（见第 6 节） |
| `state_schema` | 继承 `AgentState`，增加自定义字段 |
| `context_schema` | 定义 context 的结构 |
| `checkpointer` / `store` | 短期记忆 / 长期记忆 |
| `middleware` | middleware 列表 |
| `name` | agent 名字，作为子 agent 嵌入时用于识别 |

**调用时同时传 `thread_id` 和 `context`：**

```python
from dataclasses import dataclass
from langgraph.checkpoint.memory import InMemorySaver

@dataclass
class Context:
    user_id: str

agent = create_agent(model="openai:gpt-5.5", tools=[], context_schema=Context, checkpointer=InMemorySaver())
agent.invoke(
    {"messages": [{"role": "user", "content": "..."}]},
    config={"configurable": {"thread_id": "t-1"}},
    context=Context(user_id="user-123"),
)
```

注意：同一个 thread 每次只传新消息，历史会从存档里恢复；重复传完整历史会导致消息重复。

**空的 agent 和直接调用模型的区别**：没有工具时，效果上等于"带 system prompt 的一次模型调用"。但模型返回一条 `AIMessage`，agent 返回整个 state；模型无状态，agent 支持存档、context、middleware。单次调用（分类、抽取、翻译）直接用模型；多轮对话或以后要扩展的用 agent。

**middleware 能提供的六类能力**（agents 页面的分类）：

| 方面 | 解决什么问题 | 示例 |
|---|---|---|
| 执行环境 | 文件读写、执行代码 | `FilesystemMiddleware`、沙箱 |
| 上下文管理 | 窗口被历史和工具结果填满 | 摘要、Memory、Skills |
| 规划与委派 | 一个窗口装不下复杂任务 | `TodoListMiddleware`、`SubAgentMiddleware` |
| 容错 | 限流、超时、临时报错 | `ModelRetryMiddleware`、`ToolRetryMiddleware` |
| 护栏 | 规则必须确定性地执行 | `PIIMiddleware` |
| 人工介入 | 危险操作前等人确认 | `HumanInTheLoopMiddleware` |

## 3. Models

文档：[Models](https://docs.langchain.com/oss/python/langchain/models)

统一的模型接口：换厂商不用改业务代码，新模型名字可以直接用。同一个模型对象既能单独调用，也能交给 `create_agent`。

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "anthropic:claude-sonnet-4-6",
    temperature=0.7,
    max_tokens=1000,
    timeout=30,
    max_retries=6,   # 默认 6；网络错误、429、5xx 自动重试，401、404 不重试
)
```

- **三种调用方式**：`invoke`（返回 `AIMessage`）、`stream`（返回可以用 `+` 拼接的 `AIMessageChunk`）、`batch`（客户端并行，`max_concurrency` 限制并发）。
- **工具调用**：`model.bind_tools([...])` 之后，模型只返回 `response.tool_calls` 这个**调用请求**，执行要自己做，或者交给 agent。`tool_choice` 可以强制调用工具，`parallel_tool_calls=False` 关闭并行调用。
- **结构化输出**：`model.with_structured_output(Pydantic模型)`。底层方式有 `json_schema`、`function_calling`、`json_mode`。`include_raw=True` 同时返回原始消息。模型拒绝回答时抛出 `ModelRefusalError`。
- **`model.profile`**：模型能力字典，包括最大输入 token 数、是否支持工具调用、推理等级等。摘要 middleware 会据此判断什么时候触发摘要。
- **推理**：内容在 `content_blocks` 里 `type` 为 `reasoning` 的块；用标准参数 `reasoning_effort` 控制强度。
- **服务端工具**：由厂商服务器执行，比如网页搜索，不产生需要送回的 `ToolMessage`。
- **可靠性和成本**：标准异常类型带 `is_retryable`（`ContextOverflowError` 不可重试，只能靠上下文管理避免）；`rate_limiter` 限流；prompt 缓存；`usage_metadata` 统计 token。
- **部署**：`base_url` 接入 OpenAI 兼容接口（vLLM、内部模型服务）；支持代理；Ollama 运行本地模型。
- **运行时换模型**：可配置模型，或者在 middleware 里用 `request.override(model=...)` 按条件选模型。
- 两层重试：模型层的 `max_retries` 管单次 API 请求，`ModelRetryMiddleware` 管 agent 层的整次模型调用。

## 4. Messages

文档：[Messages](https://docs.langchain.com/oss/python/langchain/messages)

**消息是模型上下文的基本单位**。上下文窗口里装的就是一个消息列表，所以 context engineering 在代码层面就是管理这个列表。

一条消息由角色、内容、元数据组成。四种类型在 agent 循环里的顺序：

```text
SystemMessage  指令
HumanMessage   用户输入
AIMessage      tool_calls = [get_weather(...), id="call_123"]
ToolMessage    工具结果，tool_call_id="call_123"
AIMessage      最终回答（不再带 tool_calls）
```

- **AIMessage**：`text`、`tool_calls`、`content_blocks`、`usage_metadata`（含推理消耗的 token）、`id`。可以手动构造插进历史，用于 few-shot。
- **ToolMessage**：`tool_call_id` 必须和对应的工具调用一致。截断历史时不能把调用和结果拆开。
- **`artifact`**：ToolMessage 上的字段，**不发给模型**，程序可以读取。适合存文档 ID、页码等元数据，既不占窗口，也不干扰模型。
- **`content` 和 `content_blocks`**：`content` 是原始内容；`content_blocks` 是跨厂商统一的标准视图。跨厂商的代码读内容优先用 `content_blocks`。
- 标准内容块类型：`text`、`reasoning`、`refusal`；`image`、`audio`、`video`、`file`；`tool_call`、`tool_call_chunk`、`invalid_tool_call`；`server_tool_call`、`server_tool_result`；`non_standard`。
- 序列化用 `dumpd` / `load`；**不要对不可信来源的数据调用 `load()`**。

## 5. Tools

文档：[Tools](https://docs.langchain.com/oss/python/langchain/tools)

**定义**

```python
@tool
def search_database(query: str, limit: int = 10) -> str:
    """在客户数据库中搜索匹配的记录。

    Args:
        query: 要搜索的关键词
        limit: 最多返回多少条结果
    """
```

- 类型注解必须写；docstring 就是工具描述。这些都会进入上下文，直接影响模型能不能选对、填对。
- 工具名用 `snake_case`；可以用 `@tool("name", description="...")` 自定义。
- 复杂参数用 Pydantic 或 JSON Schema 作为 `args_schema`，用 `Literal` 限定可选值。
- `config`、`runtime` 是保留参数名。

**ToolRuntime**：在签名里加 `runtime: ToolRuntime`，框架自动注入，**不会出现在模型看到的 schema 里**。

| 访问 | 内容 |
|---|---|
| `runtime.state` | 短期记忆 |
| `runtime.context` | 本次调用的只读配置 |
| `runtime.store` | 长期记忆 |
| `runtime.stream_writer` | 推送执行进度 |
| `runtime.execution_info` | thread ID、run ID、重试次数 |
| `runtime.tool_call_id` | 当前工具调用的 ID |

类型参数写法：`ToolRuntime[上下文类型, 状态类型]`。

**返回值**

- 字符串、字典、多模态内容块列表：转成 ToolMessage 交给模型。
- `Command(update={...})`：同时修改 state。**update 里必须带一条 tool_call_id 匹配的 ToolMessage**，否则抛 `ValueError`。可能被并行修改的字段要定义 reducer。
- `return_direct=True`：结果直接作为最终答案，不再调用模型。并行调用时，只有这一轮所有工具都设置了才会直接结束。

**报错处理**：交给 `wrap_tool_call` middleware，把异常转成模型能看懂、能据此修正的 ToolMessage。

**动态工具选择**：工具太多会挤占上下文、增加出错率。

- 过滤预先注册的工具：`wrap_model_call` 里用 `request.override(tools=...)`，依据可以来自 state、store 或 context。这同时也是权限控制。
- 运行时注册新工具（比如来自 MCP）：`wrap_model_call` 把工具加进请求，`wrap_tool_call` 负责执行。

**工具在哪里执行**

| 类型 | 执行位置 |
|---|---|
| 普通工具 | 你的服务端进程 |
| Headless 工具 | 客户端（浏览器）；服务端只注册 schema，通过暂停恢复传回结果 |
| 服务端工具 | 模型厂商的服务器 |
| 预置工具包 | 你的服务端 |
| MCP 工具 | MCP 服务器 |

## 6. 结构化输出

文档：[Structured output](https://docs.langchain.com/oss/python/langchain/structured-output)

让 agent 最后返回一个程序可以直接使用的数据对象，而不是需要解析的文字。这是 agent 层的做法；模型层用 `with_structured_output`（见第 3 节）。

```python
from pydantic import BaseModel, Field

class ContactInfo(BaseModel):
    """一个人的联系方式"""
    name: str = Field(description="姓名")
    email: str = Field(description="邮箱")

agent = create_agent(model="gpt-5.5", response_format=ContactInfo)
result = agent.invoke({"messages": [{"role": "user", "content": "提取联系方式：John Doe, john@example.com"}]})
result["structured_response"]   # ContactInfo(name='John Doe', email='john@example.com')
```

- schema 可以用 Pydantic（返回实例）、dataclass、TypedDict、JSON Schema 字典（后三种返回 dict）。JSON Schema 顶层必须有 `title` 和 `description`。
- schema 的 docstring 和 `Field(description=...)` 都会进入上下文，写法和工具描述一样重要。

**`response_format` 的取值**

| 取值 | 行为 |
|---|---|
| `ProviderStrategy(schema)` | 用厂商原生的结构化输出 |
| `ToolStrategy(schema)` | 把 schema 变成一个"交答案"的工具 |
| 直接传 schema 类型 | 根据 `model.profile` 自动选择：支持原生结构化输出就用 Provider，否则用 Tool |
| `None` | 不要结构化输出 |

- JSON Schema 字典不会被自动识别，必须显式包一层策略。
- agent 带工具时，模型必须支持工具调用和结构化输出同时使用。

**两种策略**

| | ProviderStrategy | ToolStrategy |
|---|---|---|
| 实现方式 | 厂商 API 强制遵守 schema | 模型调用"交答案"工具，参数就是结果，调用后循环结束 |
| 可靠性 | 最高；`strict=True` 开启严格模式（部分厂商支持） | 依赖模型填对参数，靠重试兜底 |
| 适用模型 | 支持原生结构化输出的模型；不支持时自动退回 Tool | 支持工具调用的模型 |
| Union 多选一 | 不支持 | `ToolStrategy(Union[A, B])`，模型按内容选一个 |
| 其他 | — | `tool_message_content` 自定义交答案后那条 ToolMessage 的内容 |

**出错重试（ToolStrategy）**：框架把错误写成 ToolMessage 交回给模型，让它改正后重新提交。常见的两种错误：一次交了多个答案（`MultipleStructuredOutputsError`），或者校验不通过（`StructuredOutputValidationError`，比如 `Field(ge=1, le=5)` 的约束没满足）。

| `handle_errors` | 行为 |
|---|---|
| `True`（默认） | 捕获所有错误，用默认模板提示重试 |
| 字符串 | 始终用这句固定的话提示 |
| 异常类型，或异常类型组成的 tuple | 只对这些异常重试，其他直接抛出 |
| 函数 `(Exception) -> str` | 按异常类型返回不同的提示 |
| `False` | 不重试，全部抛出 |

**模型拒绝回答**：`ProviderStrategy` 抛出 `StructuredOutputValidationError`；`ToolStrategy` 正常结束但没有 `structured_response`。加上 `ModelRefusalMiddleware()`（需要 `langchain>=1.4.9`），两种策略都统一抛出 `ModelRefusalError`。

**chain 里的解析错误**：`prompt | model | parser` 这样的 chain 没有内置重试。首选 `with_structured_output`；否则用 `langchain-classic` 的 `OutputFixingParser`，解析失败时把错误输出、格式说明和报错交给模型修正，但不带原始 prompt；需要原始 prompt 时用 `RetryOutputParser`。

## 7. Middleware

文档：[Overview](https://docs.langchain.com/oss/python/langchain/middleware/overview)、[Prebuilt](https://docs.langchain.com/oss/python/langchain/middleware/built-in)、[Custom](https://docs.langchain.com/oss/python/langchain/middleware/custom)

**middleware 是 agent 循环上预留的插槽**。循环本身保持不变，每个功能写成一个独立的 middleware 挂进去。它也是 LangChain 里做 context engineering 的主要手段。

```python
# ← before_agent：任务开始前，一次
for _ in range(max_steps):
    # ← before_model：每次调模型前
    # ← wrap_model_call：包住这次模型调用
    msg = call_llm(messages, tools)
    # ← after_model：模型返回后
    if not msg.tool_calls:
        break
    for call in msg.tool_calls:
        # ← wrap_tool_call：包住这次工具调用
        messages.append(run_tool(call))
# ← after_agent：任务结束后，一次
```

**节点式和包裹式**

- **节点式**（`before_*` / `after_*`）：在循环里加一个步骤，读写 state。签名 `(state, runtime) -> dict | None`，返回字典合并进 state，带 `"jump_to": "end"` 可以提前结束。**修改会写进 state 并存档，是永久的。**
- **包裹式**（`wrap_model_call` / `wrap_tool_call`）：给原有的模型调用或工具调用套一层，控制这一次怎么调。签名 `(request, handler)`。**用 `request.override(...)` 改的只是这一次的请求，state 不变。**
- 选择方法：需要碰到这次调用本身，就用包裹式；只是在调用前后看一眼、改一下 state，就用节点式。

**handler**：执行这次调用的函数。调用一次是正常执行，多次是重试，不调用是拦截。有多个 middleware 时，handler 代表"后面剩下的所有步骤"，一层套一层。

**执行顺序**：`before_*` 按列表顺序；`after_*` 倒序；`wrap_*` 第一个在最外层。关键的 middleware 放前面。

**两种写法**：只用一个 hook 用装饰器；多个 hook、需要配置、自定义 state、要同时提供异步版本（方法名加 `a` 前缀）时用类。

```python
from langchain.agents.middleware import wrap_tool_call
from langchain.messages import ToolMessage

@wrap_tool_call
def clean_tool_result(request, handler):
    try:
        result = handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"工具 {request.tool_call['name']} 执行失败：{e}。请检查参数后重试。",
            tool_call_id=request.tool_call["id"],
            status="error",
        )
    if isinstance(result, ToolMessage) and isinstance(result.content, str) and len(result.content) > 2000:
        result.content = result.content[:2000] + "\n...（结果过长，已截断）"
    return result
```

`ModelRequest` 上常用的字段：`messages`、`tools`、`system_message`（始终是 `SystemMessage`，修改时用 `content_blocks` 追加）、`model`、`state`、`runtime`。`@dynamic_prompt` 是动态生成 system prompt 的便捷装饰器。

**内置 middleware**

| 类别 | middleware |
|---|---|
| 上下文管理 | `SummarizationMiddleware`、`ContextEditingMiddleware`、`LLMToolSelectorMiddleware` |
| 容错 | `ToolErrorMiddleware`、`ToolRetryMiddleware`、`ModelRetryMiddleware`、`ModelFallbackMiddleware`、`ModelCallLimitMiddleware`、`ToolCallLimitMiddleware` |
| 复杂能力 | `HumanInTheLoopMiddleware`（必须配 checkpointer）、`TodoListMiddleware`、子 agent |
| 护栏 | `PIIMiddleware` |

## 8. 短期记忆

文档：[Short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)

短期记忆就是单个 thread 内的 state，主要是 `messages`，由 checkpointer 存档。每次调用和每完成一步时更新，每一步开始时读取。生产环境用 `PostgresSaver`，先调用 `checkpointer.setup()` 建表。

**为什么要管理**：历史太长会装不下；装得下也会让模型分心、变慢、变贵。

| 策略 | 做法 | 代价 |
|---|---|---|
| 裁剪 | 只保留开头和最近几条 | 中间信息丢失 |
| 删除 | `RemoveMessage(id=...)` 或 `RemoveMessage(id=REMOVE_ALL_MESSAGES)` | 信息丢失 |
| 摘要 | 用模型总结早期历史并替换原文 | 多一次模型调用 |

```python
SummarizationMiddleware(model="gpt-5.4-mini", trigger=("tokens", 4000), keep=("messages", 20))
```

- 删除或裁剪后历史必须合法：有些厂商要求从 user 消息开始；带工具调用的 AI 消息后面必须紧跟对应的工具结果。
- 用 `before_model` 裁剪会**永久删除**；只想这一轮少发、保留完整历史，用 `wrap_model_call` 加 `request.override(messages=...)`。
- 读写位置：工具里（`runtime.state` 读，`Command` 写）、`@dynamic_prompt`、`before_model`、`after_model`（比如删除包含敏感词的回复）。
- 工具发现前置条件不满足时，可以返回一条 ToolMessage 引导模型先调用别的工具。

## 9. 长期记忆

文档：[Long-term memory](https://docs.langchain.com/oss/python/langchain/long-term-memory)

长期记忆跨 thread 保存，基于 LangGraph store，数据是按"命名空间加键"组织的 JSON 文档。**短期记忆是自动的，长期记忆是主动的。**

```python
store.put(("users",), user_id, {"name": "张三"})
store.get(("users",), user_id)
store.search(namespace, filter={"my-key": "my-value"}, query="语言偏好")   # 配置 embedding 后可语义检索
```

工具里通过 `runtime.store` 读写，`user_id` 从 `runtime.context` 取。生产环境用 `PostgresStore`、Redis、MongoDB 等。

**设计时要想清楚的问题**

- **谁决定读取**：做成工具由模型按需调用（省窗口，但可能忘了调）；或在 middleware 里自动注入 prompt（稳定，但占窗口）。
- **什么时候写入**：对话中由模型调用工具写入；或对话结束后在后台提取。
- **记什么**：语义记忆（事实）、情景记忆（过去的经历，可做 few-shot）、程序性记忆（规则和指令，比如 `AGENTS.md`）。

## 10. MCP

文档：[MCP](https://docs.langchain.com/oss/python/langchain/mcp/index)、[Connections](https://docs.langchain.com/oss/python/langchain/mcp/connections)、[Authentication](https://docs.langchain.com/oss/python/langchain/mcp/auth)

MCP 是统一"应用怎么把工具和上下文提供给模型"的开放协议。工具以 MCP 服务器的形式实现一次，任何 MCP 客户端都能用。**它统一的是工具从哪里来、怎么连接，不改变 function calling 本身。**

```python
from langchain.mcp import MCPAdapter

async with MCPAdapter("https://example.com/mcp") as adapter:
    tools = await adapter.list_tools()
    agent = create_agent("claude-sonnet-5", tools)
```

- 需要 `langchain[mcp]>=1.4.0`，目前是 beta；底层基于 FastMCP；接口是异步的。
- 可以练手的公开服务器：`https://docs.langchain.com/mcp`。

**传输方式**：URL 字符串走 Streamable HTTP；`Path` 对象启动子进程走 stdio；FastMCP 实例在进程内直连（适合测试）；`MCPConfig` 字典连接多个服务器。字符串必须是 URL 格式，防止把文件路径当脚本执行。

**连接**

- 返回的工具是可重入的：每次调用工具各开一个会话，所以退出 `async with` 后 agent 仍可用。需要多次调用共用会话时，调用 agent 时保持 adapter 打开。
- 多个服务器：`MCPConfig` 合并成一个连接，工具名加前缀，但所有服务器共用一个协议版本；`ClientGroup` 每个服务器独立连接，各自保留认证方式和协议版本。
- 部署：在 graph 工厂函数里每次运行重新发现工具；共享 HTTP 连接池；`list_tools(cache_mode="use" | "refresh" | "bypass")` 缓存工具列表。
- 协议版本：旧版用 `initialize` 握手，新版（`2026-07-28` 及以后）用 `server/discover`。新旧混用时要给它们独立的连接。

**认证**：认证信息配置在 `fastmcp.Client` 上，凭证完全不经过模型。

| 场景 | 做法 |
|---|---|
| 固定 token | `Client(url, auth=token)` |
| OAuth 登录 | `Client(url, auth="oauth")`，需要时配置 token 存储 |
| 多个服务器各自认证 | `ClientGroup`，每个 client 单独设置 `auth` |
| 生产多用户 | 服务端认证用户（`runtime.user`），在 graph 工厂函数里按用户创建带专属凭证的 client，缓存也按用户隔离 |

经过服务端认证的 `runtime.user` 比调用方传入的 context 更可信，涉及权限时以它为准。

## 11. 流式输出

文档：[Event streaming](https://docs.langchain.com/oss/python/langchain/event-streaming)、[Streaming](https://docs.langchain.com/oss/python/langchain/streaming)

agent 一次运行可能要几秒到几十秒，流式输出可以实时展示文字、工具调用和执行进度。**新项目用 event streaming。**

```python
stream = agent.stream_events(input, version="v3")
for message in stream.messages:
    for delta in message.text:
        print(delta, end="", flush=True)
final_state = stream.output
```

| 投影 | 内容 |
|---|---|
| `stream.messages` | 每次模型调用一个对象：`.text`、`.reasoning`、`.tool_calls`（正在生成的调用参数）、`.output` |
| `stream.tool_calls` | 工具执行过程：输入、输出增量、最终输出、报错 |
| `stream.values` / `stream.output` | 每一步的 state / 最终 state |
| `stream.subagents` / `stream.subgraphs` | 命名的子 agent / 所有子图 |
| `stream.extensions` | 自定义 transformer 的数据 |

- 同时消费多种数据：异步用 `astream_events` 加 `asyncio.gather`；同步用 `stream.interleave(...)`。
- 涉及流式输出的护栏要在流这一层做：`PIIMiddleware(..., apply_to_output=True)` 在数据推送出去之前脱敏，而 `after_model` 修改 state 时 token 已经推送出去了。

**底层的 `stream_mode`**（读旧代码、用 LangGraph 时需要）：

| 模式 | 内容 |
|---|---|
| `updates` | 每步完成后的 state 更新；HITL 中断也在这里 |
| `messages` | `(token, metadata)` |
| `custom` | `stream_writer` 推送的自定义数据 |

- 可以传列表组合多种模式；`version="v2"` 统一成 `{"type", "ns", "data"}` 格式。
- agent 作为节点放进父图时，要加 `subgraphs=True` 才能拿到内部 agent 的 token。
- 关闭某个模型的流式输出：`streaming=False` 或 `disable_streaming=True`。

## 12. LangChain 的上下文管理

上下文管理最后都落在一件事上：**每次调用模型之前，决定这次请求里装什么**。一次请求由三部分组成：system prompt、消息列表、工具列表。LangChain 提供三种改它们的方式：

| 手段 | 改的是什么 | 持久性 |
|---|---|---|
| `wrap_model_call` 加 `request.override(...)` | 这一次请求的 prompt、消息、工具、模型 | 只影响这一次，state 不变 |
| `before_model` / `after_model` 返回字典 | state 本身（比如删掉消息） | 永久写入 state 并存档 |
| `wrap_tool_call` | 工具结果和报错变成什么样的 ToolMessage | 结果进入消息历史 |

判断一个机制算不算上下文管理：**它有没有改变模型看到的东西。**

### 工具

工具在上下文里占三处位置：schema、调用结果、报错。

| 问题 | 做法 |
|---|---|
| schema 写清楚 | `@tool` 从函数名、类型注解、docstring 生成 schema；复杂参数用 `args_schema`，`Literal` 限定可选值 |
| 不该让模型填的参数不暴露 | `ToolRuntime` 注入 state、context、store，不出现在 schema 里；user_id 从 context 取，模型改不了 |
| 工具太多 | `wrap_model_call` 里 `request.override(tools=...)` 按条件过滤；`LLMToolSelectorMiddleware` 先用小模型挑选；再多就拆成子 agent |
| 工具从外部来 | MCP 的 `MCPAdapter` 发现工具；或运行时注册（`wrap_model_call` 加工具，`wrap_tool_call` 执行） |
| 结果太长 | `wrap_tool_call` 截断或精简；`artifact` 存模型不需要看的数据；`ContextEditingMiddleware` 清理旧工具结果 |
| 结果不需要再经过模型 | `return_direct=True` 直接作为最终答案 |
| 工具要改 state | 返回 `Command(update=...)`，同时带一条对应的 ToolMessage |

### 短期记忆

| 问题 | 做法 |
|---|---|
| 多轮对话要记住历史 | `checkpointer` 加 `thread_id`，每一步自动存档，下一轮自动恢复；每次只传新消息 |
| 消息怎么合并 | `messages` 用 `add_messages` reducer：新消息追加，`RemoveMessage` 删除；其他字段默认覆盖 |
| 历史太长 | 裁剪、删除（`RemoveMessage`）、摘要（`SummarizationMiddleware`，按 token 数或消息数触发，根据 `model.profile` 判断窗口大小） |
| 永久删还是这一轮少发 | `before_model` 删除是永久的；`wrap_model_call` 加 `override(messages=...)` 只影响这一次 |
| 删完之后历史不合法 | 从 user 消息开始；带工具调用的 AI 消息后面必须紧跟对应的工具结果 |
| 任务进度 | 自定义 `state_schema` 字段；`TodoListMiddleware` 往 state 里加 `todos` |
| 一个窗口装不下复杂任务 | 子 agent 隔离上下文，主 agent 只拿到最终结果 |

### 长期记忆

| 问题 | 做法 |
|---|---|
| 存在哪 | `store`，按"命名空间加键"存 JSON；配置 embedding 后支持语义检索 |
| 按谁隔离 | `user_id` 从 context 取，用作命名空间 |
| 谁决定读取 | 做成工具由模型按需调用（省窗口，可能忘了调）；或 middleware 自动注入 prompt（稳定，每次占窗口） |
| 什么时候写入 | 对话中由模型调用工具写入；或对话结束后在后台提取 |
| 记什么 | 语义记忆（事实、偏好）、情景记忆（过去的经历）、程序性记忆（规则和指令，比如 `AGENTS.md`） |

### 兜底与 HITL

兜底和 HITL 主要属于工程和运行时的工作，但其中有一部分会改变模型看到的内容。

**会改变模型看到的内容（属于上下文管理）**

| 场景 | 做法 |
|---|---|
| 工具报错 | `ToolErrorMiddleware`，或在 `wrap_tool_call` 里把异常转成说清楚原因和下一步的 ToolMessage |
| 结构化输出填错 | `ToolStrategy` 的 `handle_errors` 把校验错误交回给模型重新提交 |
| HITL 拒绝 | 拒绝理由作为 ToolMessage 交给模型，模型据此调整 |

**不改变模型看到的内容（属于运行时兜底）**

| 场景 | 做法 |
|---|---|
| 网络错误、限流 | 模型层 `max_retries`；agent 层 `ModelRetryMiddleware`、`ToolRetryMiddleware` |
| 模型不可用 | `ModelFallbackMiddleware` 切换备用模型 |
| 死循环、费用失控 | `ModelCallLimitMiddleware`、`ToolCallLimitMiddleware` |
| 模型拒绝回答 | `ModelRefusalMiddleware` 统一抛出 `ModelRefusalError` |
| 敏感信息 | `PIIMiddleware`；流式输出时脱敏加 `apply_to_output=True` |

**HITL 的用法**

```python
agent = create_agent(
    model="gpt-5.5",
    tools=[send_email, read_file],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={"send_email": True, "read_file": False})],
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "t-1"}}
agent.invoke({"messages": [...]}, config=config)                                  # 执行到 send_email 前暂停
agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config)  # 用同一个 thread_id 恢复
```

- 暂停前状态已经存进 checkpointer，所以必须配 checkpointer，恢复时必须用同一个 thread_id。
- 人可以批准、修改参数后执行、拒绝；可以按工具配置允许哪些选择。

### 总对应表

| context engineering 的内容 | LangChain 里的做法 |
|---|---|
| 指令 | `system_prompt`；`@dynamic_prompt` 或 `wrap_model_call` 动态生成 |
| 当前任务和进度 | 自定义 state 字段；`TodoListMiddleware` |
| 领域知识 | 检索工具（RAG）；Skills middleware 按需加载 |
| 短期记忆 | checkpointer 加 `thread_id`；摘要、裁剪、删除 |
| 长期记忆 | store 加 context 里的 `user_id` |
| 工具定义 | `@tool` 的名字、docstring、参数说明 |
| 工具选择 | `wrap_model_call` 过滤工具；`LLMToolSelectorMiddleware` |
| 工具结果和报错 | `wrap_tool_call` 精简结果、转述报错；`artifact` 存不给模型看的数据；`ContextEditingMiddleware` 清理旧结果 |
| 环境信息 | `wrap_model_call` 注入当前时间、用户身份等 |
| 输出格式 | `response_format` 的 schema 描述；ToolStrategy 把校验错误交回给模型重试 |
