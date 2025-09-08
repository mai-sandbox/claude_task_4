"""Define the agent's tools."""

import uuid
from enum import Enum
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field


class MemoryCategory(str, Enum):
    """Categories for memory classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"
    OTHER = "other"


class CategoryClassification(BaseModel):
    """Model for categorizing memory content."""
    category: MemoryCategory = Field(
        description="The category of the memory: personal (family, hobbies, health, personal relationships), professional (work, career, business), or other (general knowledge, facts)"
    )
    reasoning: str = Field(
        description="Brief explanation for why this memory falls into the chosen category"
    )


async def propose_memory(
    content: str,
    context: str,
    category: MemoryCategory,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Propose a memory for storage with user confirmation.

    This will present the memory to the user for approval before saving.
    If approved, the memory will be stored with the specified category.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category this memory belongs to (personal, professional, other)
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Store the proposed memory details for confirmation
    return {
        "content": content,
        "context": context,
        "category": category,
        "memory_id": memory_id,
        "user_id": user_id,
        "store": store
    }


async def upsert_memory(
    content: str,
    context: str,
    category: MemoryCategory,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Upsert a memory in the database with category.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category this memory belongs to (personal, professional, other)
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    mem_id = memory_id or uuid.uuid4()
    # Store with category-based key structure
    await store.aput(
        ("memories", user_id, category.value),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category.value},
    )
    return f"Stored {category.value} memory {mem_id}"
