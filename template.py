"""
Conversation templating logic for the AIMO-3 MCTS solver.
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
        HARMONY_GPT_OSS = "harmony-gpt-oss"
        GPT_3_5 = "gpt-3.5-turbo"
        GPT_4 = "gpt-4"

    class ReasoningEffort:
        LOW = "low"
        MEDIUM = "medium"
        HIGH = "high"

    class ToolNamespaceConfig:
        def __init__(self, name: str, description: str, tools: list = None):
            self.name = name
            self.description = description
            self.tools = tools or []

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
        def __init__(self, role: str, name: str = None):
            self.role = role
            self.name = name

    class TextContent:
        def __init__(self, text: str):
            self.text = text
            
        def __str__(self):
            return self.text

    class Message:
        """Mock Message representing a chat message in the conversation history."""
        def __init__(self, role: str = None, content = None, author: Author = None):
            self._recipient = None
            self._channel = None
            
            if author is not None:
                self.author = author
                self.role = author.role
            else:
                self.role = role
                self.author = Author(role=role)
                
            if isinstance(content, list):
                self.content = content
            elif isinstance(content, str):
                self.content = [TextContent(content)]
            elif content is not None:
                self.content = [content]
            else:
                self.content = []

        @classmethod
        def from_role_and_content(cls, role: str, content):
            return cls(role=role, content=content)

        def with_recipient(self, recipient: str):
            self._recipient = recipient
            return self

        def with_channel(self, channel: str):
            self._channel = channel
            return self

        @property
        def recipient(self) -> str:
            return self._recipient

        @property
        def channel(self) -> str:
            return self._channel

        def to_dict(self) -> dict:
            """Formats the message structure for standard OpenAI API consumption."""
            text_val = ""
            if self.content:
                text_val = "".join(str(c) for c in self.content)
            return {
                "role": self.role,
                "content": text_val
            }

    class Conversation:
        """Mock Conversation that contains list of messages."""
        def __init__(self, messages=None):
            self.messages = messages or []

        @classmethod
        def from_messages(cls, messages: list):
            return cls(messages)


    class MockHarmonyEncoder:
        """Mock encoder matching the openai_harmony tokenizer interfaces for local execution."""
        
        def stop_tokens_for_assistant_actions(self) -> list[int]:
            return []  # No specific integer stop tokens locally

        def render_conversation_for_completion(self, conversation: Conversation, role: str) -> str:
            # Under mock, since standard OpenAI API takes string prompt in Completion,
            # we serialize the conversation directly into a string.
            text_prompt = ""
            for m in conversation.messages:
                content_str = "".join(str(c) for c in m.content)
                text_prompt += f"<|im_start|>{m.role}\n{content_str}<|im_end|>\n"
            text_prompt += f"<|im_start|>{role}\n"
            return text_prompt

        def parse_messages_from_completion_tokens(self, token_buffer: list, role: str) -> list[Message]:
            # Under mock, the token_buffer can contain string tokens.
            # We join them and create a Message.
            text_content = "".join(str(t) for t in token_buffer)
            # Check for tool call signature to determine routing.
            # E.g., if it prints tool instructions or format recipient
            recipient = None
            channel = None
            
            # Simple heuristic: if assistant writes a python block, route it to python
            if "```python" in text_content:
                recipient = "python"
            else:
                channel = "final"
                
            msg = Message(role=role, content=text_content)
            if recipient:
                msg.with_recipient(recipient)
            if channel:
                msg.with_channel(channel)
                
            return [msg]

    def load_harmony_encoding(name: str):
        return MockHarmonyEncoder()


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
