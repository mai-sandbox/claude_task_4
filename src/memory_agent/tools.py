"""Define he agent's tools."""

import uuid
from typing import Annotated, Literal, Optional

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field


class MemoryCategory(BaseModel):
    """Classify the category of a memory."""
    category: Literal["personal", "professional", "other"] = Field(
        description="The category of the memory: personal (relationships, hobbies, health, family), professional (work, career, business), or other (general knowledge, preferences, etc.)"
    )
    reasoning: str = Field(description="Brief explanation for the categorization")


async def categorize_and_upsert_memory(
    content: str,
    context: str,
    category: Literal["personal", "professional", "other"],
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Categorize and upsert a memory in the database.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of the memory (personal, professional, or other)
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored {category} memory {mem_id}"


async def retrieve_memories_by_category(
    query: str,
    categories: list[Literal["personal", "professional", "other"]],
    *,
    limit: int = 10,
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Retrieve memories filtered by categories.
    
    Args:
        query: The query to search for
        categories: List of categories to search within
        limit: Maximum number of memories to return
    """
    all_memories = []
    for category in categories:
        memories = await store.asearch(
            ("memories", user_id, category),
            query=query,
            limit=limit,
        )
        all_memories.extend(memories)
    
    # Sort by score and limit
    all_memories.sort(key=lambda x: x.score, reverse=True)
    return all_memories[:limit]


# Keep the old function for backward compatibility
async def upsert_memory(
    content: str,
    context: str,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Upsert a memory in the database.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id),
        key=str(mem_id),
        value={"content": content, "context": context},
    )
    return f"Stored memory {mem_id}"
