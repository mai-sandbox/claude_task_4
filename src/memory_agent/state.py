"""Define the shared values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Any

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated


@dataclass(kw_only=True)
class State:
    """Main graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The messages in the conversation."""
    
    pending_memories: Optional[list[dict[str, Any]]] = None
    """Memories awaiting user confirmation."""
    
    conversation_category: Optional[str] = None
    """Detected category of the current conversation."""
    
    user_confirmation: Optional[str] = None
    """User's confirmation response for memory storage."""


__all__ = [
    "State",
]
