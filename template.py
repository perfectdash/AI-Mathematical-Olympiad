"""
Conversation templating logic for the AIMO-3 solver.
Provides the AIMO3Template class, which formats prompts and tool configs.
Includes automatic fallbacks to allow running the codebase on a local PC
without the proprietary `openai_harmony` package.
"""

import logging

logger = logging.getLogger(__name__)

try:
    from openai_harmony import (
        HarmonyEncodingName,
        load_harmony_encoding,
        SystemContent,
        ReasoningEffort,
        ToolNamespaceConfig,
        Author,
        Message,
        Role,
        TextContent,
        Conversation
    )
    HAS_HARMONY = True
    logger.info("Successfully imported openai_harmony package.")
except ImportError:
    HAS_HARMONY = False
    logger.warning("openai_harmony package not found. Using local mock fallbacks for offline execution.")

    # -------------------------------------------------------------------------
    # Local Mocks for Offline/Local Playback
    # -------------------------------------------------------------------------
    class HarmonyEncodingName:
        GPT_3_5 = "gpt-3.5-turbo"
        GPT_4 = "gpt-4"

    def load_harmony_encoding(name: str):
        return None

    class ReasoningEffort:
        LOW = "low"
        MEDIUM = "medium"
        HIGH = "high"

    class ToolNamespaceConfig:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class SystemContent:
        """Mock SystemContent that mirrors the openai_harmony interface using method chaining."""
        def __init__(self):
            self.model_identity = ""
            self.reasoning_effort = ReasoningEffort.HIGH
            self.tools = None

        @classmethod
        def new(cls):
            return cls()

        def with_model_identity(self, identity: str):
            self.model_identity = identity
            return self

        def with_reasoning_effort(self, reasoning_effort: str):
            self.reasoning_effort = reasoning_effort
            return self

        def with_tools(self, tool_config: ToolNamespaceConfig):
            self.tools = tool_config
            return self

        def __str__(self):
            return self.model_identity

    class Role:
        SYSTEM = "system"
        USER = "user"
        ASSISTANT = "assistant"
        TOOL = "tool"

    class Author:
        def __init__(self, role: str):
            self.role = role

    class TextContent:
        def __init__(self, text: str):
            self.text = text
            
        def __str__(self):
            return self.text

    class Message:
        """Mock Message representing a chat message in the conversation history."""
        def __init__(self, role: str, content):
            self.role = role
            self.content = content

        @classmethod
        def from_role_and_content(cls, role: str, content):
            # If content is string, wrap it in mock content
            if isinstance(content, str):
                content = TextContent(content)
            return cls(role, content)

        def to_dict(self) -> dict:
            """Formats the message structure for standard OpenAI API consumption."""
            return {
                "role": self.role,
                "content": str(self.content)
            }

    class Conversation:
        """Mock Conversation that contains list of messages."""
        def __init__(self, messages=None):
            self.messages = messages or []


class AIMO3Template:
    """
    Template class to build system message and user message conversation structure.
    Works inside Kaggle notebooks (with Harmony) and locally (using standard API dicts).
    """

    def __init__(self):
        pass

    def get_system_content(self, system_prompt: str, tool_config: ToolNamespaceConfig) -> SystemContent:
        """
        Creates the SystemContent configuration incorporating model identity (prompt),
        reasoning level, and tool configurations.
        """
        return (
            SystemContent.new()
            .with_model_identity(system_prompt)
            .with_reasoning_effort(reasoning_effort=ReasoningEffort.HIGH)
            .with_tools(tool_config)
        )

    def apply_chat_template(
        self,
        system_prompt: str,
        user_prompt: str,
        tool_config: ToolNamespaceConfig
    ) -> list[Message]:
        """
        Applies prompt structures to generate a list containing the system instructions
        and the initial user question message.
        """
        system_content = self.get_system_content(system_prompt, tool_config)
        system_message = Message.from_role_and_content(Role.SYSTEM, system_content)
        user_message = Message.from_role_and_content(Role.USER, user_prompt)
        
        return [system_message, user_message]
