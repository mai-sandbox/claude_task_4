"""Define the shared values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated


@dataclass(kw_only=True)
class State:
    """Main graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The messages in the conversation."""
    
    pending_memory: Optional[Dict[str, str]] = None
    """A memory awaiting user confirmation before saving."""
    
    awaiting_confirmation: bool = False
    """Whether the agent is waiting for user confirmation."""


__all__ = [
    "State",
]
