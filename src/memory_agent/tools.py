"""Define he agent's tools."""

import uuid
from typing import Annotated, Optional
from enum import Enum

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


class MemoryCategory(str, Enum):
    """Memory categories for classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"  
    OTHER = "other"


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
        category: The category of the memory - personal, professional, or other.
            Personal: family, friends, hobbies, personal interests, health, emotions
            Professional: work, career, skills, education, business contacts
            Other: general knowledge, preferences, miscellaneous facts
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    mem_id = memory_id or uuid.uuid4()
    
    # Store with category-based namespace
    namespace = ("memories", user_id, category.value)
    await store.aput(
        namespace,
        key=str(mem_id),
        value={"content": content, "context": context, "category": category.value},
    )
    return f"Stored {category.value} memory {mem_id}"


async def classify_message_category(messages: list, llm) -> MemoryCategory:
    """Classify the category of messages for memory retrieval.
    
    Args:
        messages: List of recent messages to classify
        llm: Language model for classification
        
    Returns:
        MemoryCategory: The predicted category
    """
    classification_prompt = """
    Analyze these messages and determine if they are primarily about:
    - PERSONAL: family, friends, hobbies, personal interests, health, emotions, personal life
    - PROFESSIONAL: work, career, skills, education, business contacts, professional development  
    - OTHER: general knowledge, preferences, facts, or mixed topics

    Messages: {messages}
    
    Respond with only one word: PERSONAL, PROFESSIONAL, or OTHER
    """
    
    message_text = "\n".join([str(msg.content) if hasattr(msg, 'content') else str(msg) for msg in messages[-3:]])
    
    response = await llm.ainvoke([{
        "role": "user", 
        "content": classification_prompt.format(messages=message_text)
    }])
    
    category_text = response.content.strip().upper()
    
    if "PERSONAL" in category_text:
        return MemoryCategory.PERSONAL
    elif "PROFESSIONAL" in category_text:
        return MemoryCategory.PROFESSIONAL
    else:
        return MemoryCategory.OTHER
