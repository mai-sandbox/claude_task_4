"""Define the shared values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated


@dataclass(kw_only=True)
class State:
    """Main graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The messages in the conversation."""
    
    pending_memories: Optional[List[Dict[str, Any]]] = None
    """Memories awaiting user confirmation before saving."""
    
    awaiting_memory_confirmation: bool = False
    """Whether the system is waiting for user confirmation to save memories."""
    
    last_memory_category: Optional[str] = None
    """The category determined for the last memory extraction."""


__all__ = [
    "State",
]
