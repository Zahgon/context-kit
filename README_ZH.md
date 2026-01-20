# context-kit

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

[English](README.md) | 中文

> **Do the simplest thing that works.**

一个极简的、框架无关的 Context Engineering 工具包。非框架，仅有纯函数与 Context 数据类。

**为学习而生** — 通过可读的、极简的代码理解 Context Engineering 概念。

## 💡 动机

> "大多数 AI Agent 的失败不是模型能力的失败，而是 Context Engineering 的失败。"

随着 LLM 变得越来越强大，瓶颈从模型智能转向了**如何管理上下文**。关于 [context rot](https://research.trychroma.com/context-rot) 的研究表明，随着上下文窗口填满，模型提取准确信息的能力会下降——所有模型都是如此。

**Context Engineering** 是为每个推理步骤动态组装最优上下文的学科。它不仅仅是"高级提示词工程"——而是将上下文视为一种**边际收益递减的有限资源**，就像操作系统中的内存一样。

Context Engineering 的四大支柱：

| 支柱 | 目的 | context-kit 模块 |
|--------|---------|-------------------|
| **Select** | JIT 检索——按需拉取信息 | `select` |
| **Write** | 将信息持久化到上下文窗口之外 | `memory` |
| **Compress** | 在保留信号的同时减少上下文大小 | `Context.compress_*` |
| **Isolate** | 在子 Agent 之间分配上下文 | 框架层面 |

context-kit 将前三个支柱实现为纯函数，让你可以与任何 Agent 框架组合使用。

> 📚 **深入阅读**：有关 Context Engineering 模式的全面指南，请参阅 [Context Engineering 博客系列](PLACEHOLDER_BLOG_URL)。

## 📦 为什么选择 context-kit？

上下文是一种边际收益递减的有限资源。随着上下文窗口填满，模型性能会下降。context-kit 提供了有效管理上下文的构建模块：

| 模块 | 目的 | 关键操作 |
|--------|---------|----------------|
| **Context** | 核心数据类 | `compress_by_rule`、`compress_by_model`、格式转换 |
| **Select** | JIT 上下文检索 | `list_dir`、`grep`、`read_file` |
| **Memory** | 上下文持久化 | `view`、`create`、`str_replace`、`insert`、`delete` |
| **Tools** | Agent 集成 | `get_memory_tools`、`get_select_tools` |

## 🚀 安装

### 使用 uv（推荐）

```bash
git clone https://github.com/keli-wen/context-kit.git
cd context-kit
uv sync                              # 安装依赖
uv run python examples/basic/00_minimal.py  # 运行示例
```

### 不使用 uv

如果你没有安装 [uv](https://docs.astral.sh/uv/)：

```bash
# 安装 uv（推荐）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 或使用 pip 从源码构建
git clone https://github.com/keli-wen/context-kit.git
cd context-kit
pip install -e .                     # 以可编辑模式安装
pip install -e ".[example]"          # 包含示例依赖
pip install -e ".[dev]"              # 包含开发依赖
```

## ⚡ 快速示例

```python
from context_kit import Context, memory, select

# 1. 从消息创建上下文
messages = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi there!"},
]
ctx = Context.from_openai(messages)
print(f"Messages: {len(ctx)}, Tokens: ~{ctx.estimate_tokens()}")

# 2. 通过清除旧的工具结果来压缩（Claude Context Editing API 风格）
ctx = ctx.compress_by_rule(keep_tool_uses=3)

# 3. 导出为不同格式
openai_msgs = ctx.to_openai()
anthropic_msgs, system = ctx.to_anthropic()
google_contents, system = ctx.to_google()
```

## 📚 核心概念

### Context：核心数据类

`Context` 类管理对话历史，支持压缩和格式转换：

```python
from context_kit import Context

# 从各种格式创建
ctx = Context.from_openai(messages)
ctx = Context.from_anthropic(messages, system="You are helpful.")
ctx = Context.from_google(contents, system="You are helpful.")

# 压缩操作
ctx = ctx.compress_by_rule(keep_tool_uses=3)  # 清除旧的工具结果
ctx = await ctx.compress_by_model(llm, keep_recent=3)  # LLM 摘要

# 导出为任意格式
openai_msgs = ctx.to_openai()
anthropic_msgs, system = ctx.to_anthropic()
```

> [!NOTE]
> **Thinking/Reasoning 格式支持**：`Message` 类支持跨提供商的 thinking blocks（Anthropic `type: "thinking"`、OpenAI/DeepSeek `reasoning_content`、Google `thought: true`）。此功能为实验性——提供商 API 可能会更改。如遇兼容性问题，请[提交 issue](https://github.com/keli-wen/context-kit/issues)。

### compress_by_rule：工具和 Thinking 清理

与 [Claude Context Editing API](https://docs.anthropic.com/en/docs/build-with-claude/context-management) 对齐。清除旧的工具结果和 thinking blocks 以减少上下文大小：

<p align="center">
  <img src="assets/context_editing_mix_strategy.png" width="700" alt="Context Editing Mixed Strategy">
</p>

```python
# 清除旧的工具结果，只保留最后 3 个
ctx = ctx.compress_by_rule(keep_tool_uses=3)

# 排除特定工具不被清除
ctx = ctx.compress_by_rule(keep_tool_uses=3, exclude_tools=["read_file"])

# 同时清除 thinking blocks
ctx = ctx.compress_by_rule(
    keep_tool_uses=3,
    clear_thinking=True,
    keep_thinking_turns=1,
)

# 将清除的内容归档到 memory（带检索指引）
ctx = ctx.compress_by_rule(
    keep_tool_uses=3,
    memory_path="./agent_data",  # 与 get_memory_tools() 使用相同路径
)
# 占位符: "[Tool result cleared. Use memory_read('/memories/tool_001_grep.md') to retrieve.]"
```

<details>
<summary>📊 示例输出</summary>

<p align="center">
  <img src="assets/compress_by_rule_example.png" width="500" alt="compress_by_rule Demo">
</p>

</details>

### compress_by_model：LLM 摘要

使用 LLM 对较旧的对话轮次进行摘要：

```python
from context_kit.llm import from_litellm

llm = from_litellm(model="gpt-4o-mini")
ctx = await ctx.compress_by_model(
    llm,
    instruction="Preserve: key decisions, unresolved issues. Discard: exploratory attempts.",
    keep_recent=3,
)
```

### Select：JIT 上下文检索

渐进式披露模式——从概览开始，逐步缩小范围，然后按需加载：

```python
from context_kit import select

# 步骤 1：了解全貌（低 token 成本）
entries = select.list_dir("./src", max_depth=2)

# 步骤 2：缩小范围
matches = select.grep(r"def \w+", "./src", file_pattern="*.py")

# 步骤 3：按需加载
content = select.read_file("./src/auth.py", start_line=40, end_line=60)
```

### Memory：上下文持久化

将信息持久化到上下文窗口之外（[Claude Memory Tool 接口](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool)）：

```python
from context_kit import memory

memory.init(path="./agent_data")

# CRUD 操作
memory.create("/memories/notes.md", "# Analysis\n\nKey findings...")
content = memory.view("/memories/notes.md")
memory.str_replace("/memories/notes.md", "old", "new")
memory.insert("/memories/notes.md", 3, "- New item")
memory.delete("/memories/notes.md")
```

### Tools：Agent 集成

为 Agent 框架导出工具定义：

```python
from context_kit import tools

# 获取所有工具，使用共享的 memory_path
all_tools = tools.get_all_tools(
    memory_path="./agent_data",
    select_path="./src",
)

# 或获取特定工具集
memory_tools = tools.get_memory_tools(memory_path="./agent_data")
select_tools = tools.get_select_tools(select_path="./src")
```

### LLM 适配器

不同 LLM 提供商的统一接口：

```python
from context_kit.llm import from_openai, from_anthropic, from_litellm

# OpenAI
llm = from_openai(model="gpt-4o-mini")

# Anthropic
llm = from_anthropic(model="claude-3-haiku-20240307")

# LiteLLM（任意提供商）
llm = from_litellm(model="gpt-4o-mini")
```

## 🔗 集成示例

```python
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool
from context_kit import Context, tools as context_kit_tools

# 使用 context-kit 工具设置 agent
ctx_tools = [FunctionTool(f) for f in context_kit_tools.get_all_tools(
    memory_path="./agent_data",
    select_path="./src",
)]

agent = ChatAgent(
    system_message="You are a helpful assistant.",
    tools=ctx_tools,
)

# 对话后，压缩上下文
history = agent.memory.get_context()
ctx = Context.from_openai(history)
compressed = ctx.compress_by_rule(keep_tool_uses=3, memory_path="./agent_data")
```

## 📂 示例

查看 `examples/` 目录：

| 示例 | 描述 |
|---------|-------------|
| `basic/00_minimal.py` | 快速开始 |
| `basic/01_select_tools.py` | JIT 上下文检索 |
| `basic/02_memory.py` | Memory 持久化 |
| `basic/03_compress_rules.py` | 工具和 thinking 清理 |
| `basic/04_compress_model.py` | LLM 摘要 |
| `integrations/camel/` | CAMEL 框架集成 |
| `integrations/adk/` | Google ADK 集成 |

## 🎯 设计哲学

| 原则 | 描述 |
|-----------|-------------|
| **极简** | 纯函数，轻量级核心 |
| **可组合** | 每个模块独立，按需组合 |
| **框架无关** | 可与任何 Agent 框架配合使用 |
| **教育性** | 代码即 Context Engineering 的文档 |

### 设计灵感

<p align="center">
  <img src="assets/prompt_engineering_vs_context_engineering.webp" width="700" alt="Prompt Engineering vs Context Engineering">
  <br>
  <em>图片来源：<a href="https://www.anthropic.com/research/building-effective-agents">Anthropic - Building Effective Agents</a></em>
</p>

Context engineering 将上下文视为结构化的 blocks（文档、工具、记忆、历史），而不是单一的提示字符串。灵感来自 Google ADK 的"[context as a compiled view](https://developers.googleblog.com/en/agent-development-kit-context-aware-multi-agent/)"理论：

> "Context is a compiled view over a richer stateful system... context engineering stops being prompt gymnastics and starts looking like systems engineering."

context-kit 提供了这种编译的原语：**Select** 检索相关 blocks，**Memory** 持久化状态，**Compress** 优化最终视图。

### context-kit 不是什么

- 不是 Agent 框架（请使用 CAMEL、LangGraph 等）
- 不是 LLM API 封装（请使用 LiteLLM、OpenAI SDK 等）
- 不是代理服务器

### 隔离模式

对于子 Agent 隔离（防止上下文污染），在框架层面组合现有原语：

```python
# 框架层面（不是 context-kit）
sub_ctx = Context.from_dict([{"role": "system", "content": system}])
sub_ctx = await run_sub_agent(sub_ctx, task)
summary = await sub_ctx.compress_by_model(llm, keep_recent=0)
parent_ctx = parent_ctx.add_message("assistant", summary_text)
```

## 🗺️ 路线图

### 已完成

- [x] Context 数据类，支持格式转换（OpenAI、Anthropic、Google）
- [x] compress_by_rule：清除工具结果和 thinking blocks（与 Claude API 对齐）
- [x] compress_by_model：基于 LLM 的摘要
- [x] Memory 模块（Claude Memory Tool 接口）
- [x] Select 模块（list_dir、grep、read_file）
- [x] LLM 适配器（OpenAI、Anthropic、LiteLLM）
- [x] Tools 导出（get_memory_tools、get_select_tools）
- [x] 添加 `Context.from_dict()` 便捷方法支持 thinking blocks
- [x] 支持 thinking/reasoning 格式：Anthropic（`type: "thinking"`）、OpenAI/DeepSeek（`reasoning_content`）、Google（`thought: true`）

### 计划中

- [ ] 添加更多集成示例（LangGraph、AutoGen）
- [ ] MCP server 格式导出
- [ ] compress_by_model 流式支持
- [ ] Memory 模块的语义搜索与向量索引（可选依赖）

## 🙏 参考资料

- [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) - Anthropic
- [Architecting Context-Aware Multi-Agent Framework](https://developers.googleblog.com/en/agent-development-kit-context-aware-multi-agent/) - Google ADK
- [Context Rot Research](https://research.trychroma.com/context-rot) - Chroma
- [Claude Context Management API](https://docs.anthropic.com/en/docs/build-with-claude/context-management) - Anthropic
- [Claude Memory Tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool) - Anthropic

## License

MIT

## Contributing

欢迎贡献！请查看 [CONTRIBUTING.md](CONTRIBUTING.md) 了解详情。
