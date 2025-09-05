"""Define the agent's tools."""

import uuid
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore
from langgraph.types import interrupt, Command

from .models import MemoryCategory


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
    """Upsert a memory in the database with user approval.

    This function requires human approval before saving any memory.
    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of the memory (personal, professional, or other).
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Request human approval before saving
    approval = interrupt({
        "action": "save_memory",
        "memory": {
            "content": content,
            "context": context,
            "category": category.value,
            "memory_id": str(memory_id) if memory_id else None
        },
        "message": f"Do you want to save this {category.value} memory? Type 'accept' to save or anything else to reject."
    })
    
    # Only save if user accepts
    if approval and str(approval).lower().strip() == "accept":
        mem_id = memory_id or uuid.uuid4()
        # Store under user_id and category namespace
        await store.aput(
            ("memories", user_id, category.value),
            key=str(mem_id),
            value={"content": content, "context": context, "category": category.value},
        )
        return f"✅ Saved {category.value} memory {mem_id}"
    else:
        return f"❌ Memory saving was rejected by user"
