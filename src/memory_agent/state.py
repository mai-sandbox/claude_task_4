"""Define the shared values."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated


@dataclass(kw_only=True)
class State:
    """Main graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The messages in the conversation."""
    
    pending_memories: Optional[list[dict]] = field(default=None)
    """Memories awaiting user confirmation."""
    
    awaiting_confirmation: bool = field(default=False)
    """Whether we're waiting for user confirmation to save memories."""


__all__ = [
    "State",
]
