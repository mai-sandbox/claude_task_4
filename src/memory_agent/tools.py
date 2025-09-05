"""Define he agent's tools."""

import uuid
from enum import Enum
from typing import Annotated, Optional
from pydantic import BaseModel

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Categories for memory classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"
    OTHER = "other"


class CategoryDetection(BaseModel):
    """Model for categorizing memories."""
    category: MemoryCategory
    confidence: float
    reasoning: str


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
    """Upsert a memory in the database.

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
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id, category.value),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category.value},
    )
    return f"Stored {category.value} memory {mem_id}"


async def detect_memory_category(
    messages: list,
    *,
    # Hide these arguments from the model.
    llm: Annotated[object, InjectedToolArg],
) -> CategoryDetection:
    """Detect the category of conversation for memory retrieval."""
    from langchain_core.messages import SystemMessage
    
    recent_messages = messages[-3:] if len(messages) > 3 else messages
    conversation_text = "\n".join([
        f"{getattr(msg, 'type', 'unknown')}: {getattr(msg, 'content', '')}" 
        for msg in recent_messages 
        if hasattr(msg, 'content') and msg.content
    ])
    
    if not conversation_text.strip():
        return CategoryDetection(
            category=MemoryCategory.OTHER,
            confidence=0.5,
            reasoning="No meaningful conversation content found"
        )
    
    categorization_prompt = f"""Analyze this conversation and determine its primary category:

Conversation:
{conversation_text}

Categories:
- personal: Personal life, family, hobbies, health, relationships, personal experiences
- professional: Work, career, business, professional development, industry topics
- other: General topics, factual questions, casual conversation, unclear context

Respond with the most appropriate category, confidence (0-1), and brief reasoning."""

    try:
        structured_llm = llm.with_structured_output(CategoryDetection)
        result = await structured_llm.ainvoke([
            SystemMessage(content=categorization_prompt)
        ])
        return result
    except Exception as e:
        # Fallback to 'other' category if detection fails
        return CategoryDetection(
            category=MemoryCategory.OTHER,
            confidence=0.3,
            reasoning=f"Category detection failed: {str(e)}"
        )
