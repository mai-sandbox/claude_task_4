"""Define he agent's tools."""

import uuid
from enum import Enum
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg, tool
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Memory categories for classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional" 
    OTHER = "other"


@tool
async def classify_memory_category(content: str, context: str) -> str:
    """Classify a memory into personal, professional, or other category.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory
        
    Returns:
        The category: 'personal', 'professional', or 'other'
    """
    # Simple keyword-based classification - could be enhanced with LLM classification
    combined_text = f"{content} {context}".lower()
    
    professional_keywords = [
        "work", "job", "career", "office", "meeting", "colleague", "boss", "project",
        "business", "client", "company", "employee", "manager", "salary", "interview",
        "professional", "workplace", "team", "deadline", "corporate", "industry"
    ]
    
    personal_keywords = [
        "family", "friend", "home", "personal", "hobby", "vacation", "relationship",
        "health", "birthday", "wedding", "children", "parents", "sibling", "pet",
        "favorite", "like", "dislike", "emotion", "feeling", "private", "love"
    ]
    
    professional_count = sum(1 for keyword in professional_keywords if keyword in combined_text)
    personal_count = sum(1 for keyword in personal_keywords if keyword in combined_text)
    
    if professional_count > personal_count:
        return MemoryCategory.PROFESSIONAL.value
    elif personal_count > professional_count:
        return MemoryCategory.PERSONAL.value
    else:
        return MemoryCategory.OTHER.value


async def upsert_memory(
    content: str,
    context: str,
    category: Optional[str] = None,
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
        category: The category of the memory (personal, professional, other).
            If not provided, will be automatically classified.
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Auto-classify if category not provided
    if category is None:
        category = await classify_memory_category(content, context)
    
    # Validate category
    if category not in [e.value for e in MemoryCategory]:
        category = MemoryCategory.OTHER.value
    
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored {category} memory {mem_id}"


async def get_memories_by_category(
    query: str,
    category: Optional[str] = None,
    limit: int = 10,
    *,
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Retrieve memories by category and query.
    
    Args:
        query: The search query for memories
        category: The category to search in (personal, professional, other).
            If not provided, searches all categories.
        limit: Maximum number of memories to retrieve
    """
    if category and category in [e.value for e in MemoryCategory]:
        # Search in specific category
        memories = await store.asearch(
            ("memories", user_id, category),
            query=query,
            limit=limit,
        )
    else:
        # Search across all categories
        all_memories = []
        for cat in MemoryCategory:
            memories = await store.asearch(
                ("memories", user_id, cat.value),
                query=query,
                limit=limit//3 + 1,  # Distribute limit across categories
            )
            all_memories.extend(memories)
        
        # Sort by relevance score and limit
        memories = sorted(all_memories, key=lambda x: x.score or 0, reverse=True)[:limit]
    
    return memories


@tool
async def request_memory_confirmation(
    content: str,
    context: str,
    category: str,
) -> str:
    """Request user confirmation before saving a memory.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory  
        category: The classified category of the memory
        
    Returns:
        A message asking for user confirmation
    """
    return f"""I want to save this {category} memory:
Content: {content}
Context: {context}

Type 'accept' to save this memory, or anything else to reject it."""
