"""Define the shared values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import Annotated

from .models import MemoryCategory


@dataclass(kw_only=True)
class State:
    """Main graph state."""

    messages: Annotated[list[AnyMessage], add_messages]
    """The messages in the conversation."""
    
    relevant_categories: Optional[List[MemoryCategory]] = None
    """The memory categories relevant to the current conversation."""


__all__ = [
    "State",
]
