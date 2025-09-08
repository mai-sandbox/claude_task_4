"""Define the agent's tools."""

import uuid
from typing import Annotated, Optional, Literal
from enum import Enum

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Categories for organizing memories."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"
    OTHER = "other"


async def classify_memory_category(
    content: str,
    context: str,
    *,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
) -> str:
    """Classify a memory into personal, professional, or other category.
    
    This function analyzes the content and context to determine the appropriate
    category for the memory.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory
        
    Returns:
        The classified category as a string
    """
    # Simple keyword-based classification logic
    content_lower = content.lower()
    context_lower = context.lower()
    
    # Professional keywords
    professional_keywords = [
        'work', 'job', 'career', 'business', 'meeting', 'project', 'client',
        'company', 'office', 'colleague', 'boss', 'manager', 'deadline',
        'presentation', 'conference', 'salary', 'promotion', 'interview',
        'skill', 'training', 'certification', 'professional', 'industry'
    ]
    
    # Personal keywords
    personal_keywords = [
        'family', 'friend', 'hobby', 'vacation', 'home', 'personal', 'health',
        'relationship', 'birthday', 'anniversary', 'wedding', 'child', 'parent',
        'sibling', 'pet', 'cooking', 'travel', 'movie', 'book', 'music',
        'sport', 'exercise', 'doctor', 'medical', 'shopping', 'restaurant'
    ]
    
    combined_text = f"{content_lower} {context_lower}"
    
    professional_score = sum(1 for keyword in professional_keywords if keyword in combined_text)
    personal_score = sum(1 for keyword in personal_keywords if keyword in combined_text)
    
    if professional_score > personal_score:
        return MemoryCategory.PROFESSIONAL.value
    elif personal_score > 0:
        return MemoryCategory.PERSONAL.value
    else:
        return MemoryCategory.OTHER.value


async def upsert_memory(
    content: str,
    context: str,
    category: Literal["personal", "professional", "other"],
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Upsert a memory in the database with category classification.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of the memory: "personal", "professional", or "other"
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Validate category
    valid_categories = [cat.value for cat in MemoryCategory]
    if category not in valid_categories:
        raise ValueError(f"Invalid category '{category}'. Must be one of: {valid_categories}")
    
    mem_id = memory_id or uuid.uuid4()
    
    # Store memory with category-based namespace
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored {category} memory {mem_id}"


async def retrieve_memories_by_category(
    query: str,
    category: Literal["personal", "professional", "other"],
    *,
    limit: int = 10,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Retrieve memories from a specific category.
    
    Args:
        query: The search query to find relevant memories
        category: The category to search in: "personal", "professional", or "other"
        limit: Maximum number of memories to retrieve
        
    Returns:
        A formatted string of memories from the specified category
    """
    memories = await store.asearch(
        ("memories", user_id, category),
        query=query,
        limit=limit,
    )
    
    if not memories:
        return f"No {category} memories found for query: {query}"
    
    formatted = "\n".join(
        f"[{mem.key}] ({category}): {mem.value} (similarity: {mem.score})" 
        for mem in memories
    )
    
    return f"Retrieved {category} memories:\n{formatted}"
