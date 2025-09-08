"""Define he agent's tools."""

import uuid
from enum import Enum
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Memory categories for organizing user memories."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"
    OTHER = "other"


async def determine_memory_category(
    content: str,
    context: str,
) -> MemoryCategory:
    """Determine the category of a memory based on its content and context.
    
    This function categorizes memories into personal, professional, or other
    based on keywords and context clues.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory
        
    Returns:
        MemoryCategory: The determined category
    """
    combined_text = f"{content} {context}".lower()
    
    # Keywords for professional category
    professional_keywords = [
        "work", "job", "career", "office", "colleague", "boss", "manager",
        "meeting", "project", "deadline", "client", "business", "company",
        "salary", "promotion", "team", "department", "skills", "interview",
        "resume", "professional", "workplace", "corporate", "industry"
    ]
    
    # Keywords for personal category
    personal_keywords = [
        "family", "friend", "hobby", "vacation", "birthday", "anniversary",
        "relationship", "spouse", "partner", "children", "kids", "parent",
        "home", "house", "personal", "health", "doctor", "medical", "food",
        "restaurant", "movie", "book", "music", "travel", "pet", "dog", "cat"
    ]
    
    professional_score = sum(1 for keyword in professional_keywords if keyword in combined_text)
    personal_score = sum(1 for keyword in personal_keywords if keyword in combined_text)
    
    if professional_score > personal_score:
        return MemoryCategory.PROFESSIONAL
    elif personal_score > professional_score:
        return MemoryCategory.PERSONAL
    else:
        return MemoryCategory.OTHER


async def request_memory_confirmation(
    content: str,
    context: str,
    category: MemoryCategory,
) -> str:
    """Request user confirmation before saving a memory.
    
    This tool should be called before saving any memory to get user approval.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory
        category: The determined category for this memory
        
    Returns:
        A message requesting user confirmation
    """
    return f"""I want to save this memory (Category: {category.value}):
Content: {content}
Context: {context}

Please respond with 'accept' to save this memory, or anything else to reject it."""


async def upsert_memory(
    content: str,
    context: str,
    *,
    category: Optional[MemoryCategory] = None,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Upsert a memory in the database with category-based organization.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of the memory (personal, professional, other).
            If not provided, it will be automatically determined.
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Determine category if not provided
    if category is None:
        category = await determine_memory_category(content, context)
    
    mem_id = memory_id or uuid.uuid4()
    
    # Store memory with category-based namespace
    namespace = ("memories", user_id, category.value)
    await store.aput(
        namespace,
        key=str(mem_id),
        value={"content": content, "context": context, "category": category.value},
    )
    return f"Stored {category.value} memory {mem_id}"
