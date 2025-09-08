"""Define he agent's tools."""

import uuid
from enum import Enum
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Categories for memory classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"
    OTHER = "other"


async def classify_memory_category(
    content: str,
    context: str,
    *,
    model: Annotated[object, InjectedToolArg],
) -> MemoryCategory:
    """Classify memory into personal, professional, or other category.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory
        model: The language model to use for classification
    
    Returns:
        MemoryCategory: The classified category
    """
    classification_prompt = f"""
    Classify the following memory into one of these categories: personal, professional, or other.

    Memory Content: {content}
    Memory Context: {context}

    Guidelines:
    - Personal: Personal life, family, relationships, hobbies, health, personal goals
    - Professional: Work, career, business, skills, education, professional relationships
    - Other: General knowledge, facts, preferences that don't fit personal/professional

    Respond with only one word: personal, professional, or other
    """
    
    response = await model.ainvoke([{"role": "user", "content": classification_prompt}])
    
    # Extract the classification from the response
    classification = response.content.strip().lower()
    
    if "personal" in classification:
        return MemoryCategory.PERSONAL
    elif "professional" in classification:
        return MemoryCategory.PROFESSIONAL
    else:
        return MemoryCategory.OTHER


async def request_memory_confirmation(
    content: str,
    context: str,
    category: MemoryCategory,
) -> str:
    """Request user confirmation before saving a memory.
    
    Args:
        content: The memory content to be saved
        context: The memory context
        category: The classified category
        
    Returns:
        A message requesting user confirmation
    """
    return f"""I'd like to save this {category.value} memory:

Content: {content}
Context: {context}
Category: {category.value}

Please type 'accept' to save this memory, or anything else to reject it."""


async def upsert_memory(
    content: str,
    context: str,
    category: Optional[MemoryCategory] = None,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
    model: Annotated[object, InjectedToolArg],
):
    """Upsert a memory in the database with category classification.

    This function now requires user confirmation before saving memories.
    Use request_memory_confirmation first to get user approval.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of the memory (personal, professional, other).
            If not provided, it will be automatically classified.
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Classify the memory category if not provided
    if category is None:
        category = await classify_memory_category(content, context, model=model)
    
    mem_id = memory_id or uuid.uuid4()
    
    # Store memory with category-based key structure
    await store.aput(
        ("memories", user_id, category.value),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category.value},
    )
    return f"Stored {category.value} memory {mem_id}"
