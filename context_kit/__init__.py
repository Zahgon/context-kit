"""context-kit: A minimal, framework-agnostic toolkit for Context Engineering.

Do the simplest thing that works.

Core modules:
- context: Context dataclass with compression operations (compress_by_rule, compress_by_model)
- message: Message dataclass with format conversion (OpenAI, Anthropic, Google)
- memory: Context Persistence (Claude Memory Tool interface)
- select: JIT Context Retrieval (list_dir, grep, read_file)
- llm: LLM callable interface and adapters
- tools: Agent-ready tool wrappers (get_memory_tools, get_select_tools)

Example:
    >>> from context_kit import Context, memory, select
    >>>
    >>> # Create context from OpenAI messages
    >>> ctx = Context.from_openai(messages)
    >>> print(f"Tokens: {ctx.estimate_tokens()}")
    >>>
    >>> # Clear old tool results, keep last 3 (Context Editing aligned)
    >>> ctx = ctx.compress_by_rule(keep_tool_uses=3, exclude_tools=["read_file"])
    >>>
    >>> # Export to different formats
    >>> openai_messages = ctx.to_openai()
    >>> anthropic_messages, system = ctx.to_anthropic()
"""

__version__ = "0.1.0"

# Modules
from context_kit import llm, memory, message, select, tools

# Context
from context_kit.context import Context

# LLM
from context_kit.llm import (
    LLMCallable,
    call_llm,
    call_llm_sync,
    from_anthropic,
    from_anthropic_async,
    from_litellm,
    from_litellm_async,
    from_openai,
    from_openai_async,
)
from context_kit.memory import (
    MemoryConfig,
    clear_all,
    create,
    delete,
    insert,
    rename,
    str_replace,
    view,
)

# Memory
from context_kit.memory import (
    init as init_memory,
)

# Message
from context_kit.message import (
    Message,
    messages_from_anthropic,
    messages_from_google,
    messages_from_openai,
    messages_to_anthropic,
    messages_to_google,
    messages_to_openai,
)

# Select
from context_kit.select import (
    FileContent,
    FileEntry,
    GrepMatch,
    SelectConfig,
    explore,
    find,
    grep,
    list_dir,
    read_file,
)
from context_kit.select import (
    configure as configure_select,
)

# Tools (agent-ready wrappers)
from context_kit.tools import (
    get_all_tools,
    get_memory_tools,
    get_select_tools,
)

# Util
from context_kit.util import estimate_tokens

__all__ = [
    "__version__",
    # Modules
    "select",
    "memory",
    "llm",
    "message",
    "tools",
    # Context
    "Context",
    # Message
    "Message",
    "messages_to_openai",
    "messages_from_openai",
    "messages_to_anthropic",
    "messages_from_anthropic",
    "messages_to_google",
    "messages_from_google",
    # Util
    "estimate_tokens",
    # LLM
    "LLMCallable",
    "call_llm",
    "call_llm_sync",
    "from_openai",
    "from_openai_async",
    "from_anthropic",
    "from_anthropic_async",
    "from_litellm",
    "from_litellm_async",
    # Select
    "list_dir",
    "grep",
    "read_file",
    "find",
    "explore",
    "configure_select",
    "SelectConfig",
    "FileEntry",
    "GrepMatch",
    "FileContent",
    # Memory
    "init_memory",
    "view",
    "create",
    "str_replace",
    "insert",
    "delete",
    "rename",
    "clear_all",
    "MemoryConfig",
    # Tools
    "get_memory_tools",
    "get_select_tools",
    "get_all_tools",
]
