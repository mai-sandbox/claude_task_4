"""Define he agent's tools."""

import uuid
from enum import Enum
from typing import Annotated, Optional
from pydantic import BaseModel, Field

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Categories for memory classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"
    OTHER = "other"


class CategorizeMemoryRequest(BaseModel):
    """Request to categorize a memory before saving."""
    content: str = Field(description="The main content of the memory")
    context: str = Field(description="Additional context for the memory")
    category: MemoryCategory = Field(description="The category of this memory (personal, professional, or other)")
    memory_id: Optional[uuid.UUID] = Field(None, description="ONLY provide if updating an existing memory")


async def prepare_memory_for_approval(
    content: str,
    context: str,
    category: MemoryCategory,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Prepare a memory for user approval.

    This function prepares memory data that will be presented to the user for approval.
    The actual saving happens after user approval.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of this memory (personal, professional, or other).
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Return memory preparation details
    return f"Prepared memory for approval: Content='{content}', Context='{context}', Category='{category.value}'"


async def determine_memory_category(
    messages_content: str,
    *,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
) -> str:
    """Determine the category of memory based on message content.
    
    Analyzes the conversation messages to determine if they relate to:
    - personal: Personal life, hobbies, family, relationships, personal interests
    - professional: Work, career, business, professional development
    - other: General topics, miscellaneous information
    
    Args:
        messages_content: The content of recent messages to analyze for categorization
    """
    # Simple keyword-based categorization for testing (in production, use LLM)
    content_lower = messages_content.lower()
    
    # Personal keywords
    personal_keywords = [
        "hobby", "hobbies", "family", "friend", "friends", "personal", "love", "enjoy",
        "guitar", "music", "weekend", "vacation", "health", "exercise", "cooking", 
        "relationship", "spouse", "children", "parents", "pet", "home", "favorite"
    ]
    
    # Professional keywords  
    professional_keywords = [
        "work", "job", "career", "office", "project", "team", "manager", "client",
        "business", "company", "development", "software", "programming", "meeting",
        "deadline", "professional", "salary", "promotion", "skills", "training"
    ]
    
    # Check for professional keywords first (more specific)
    if any(keyword in content_lower for keyword in professional_keywords):
        return "professional"
    
    # Check for personal keywords
    if any(keyword in content_lower for keyword in personal_keywords):
        return "personal"
    
    # Default to other
    return "other"


async def upsert_memory(
    content: str,
    context: str,
    category: str,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Upsert a memory in the database with category support.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of this memory (personal, professional, or other).
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Validate category
    if category not in ["personal", "professional", "other"]:
        category = "other"
    
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored memory {mem_id} in {category} category"
