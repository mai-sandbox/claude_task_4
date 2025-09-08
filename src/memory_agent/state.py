"""Define the shared values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated


@dataclass(kw_only=True)
class State:
    """Main graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The messages in the conversation."""
    
    current_category: Optional[str] = None
    """The category classification for current conversation context."""
    
    pending_memory: Optional[Dict[str, Any]] = None
    """Memory proposal awaiting user confirmation."""
    
    user_input: Optional[str] = None
    """User's response to memory confirmation request."""


__all__ = [
    "State",
]
