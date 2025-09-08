"""Define he agent's tools."""

import uuid
from typing import Annotated, Optional
from enum import Enum
from pydantic import BaseModel

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore
from langchain.chat_models import init_chat_model


class MemoryCategory(str, Enum):
    """Categories for memory classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional"  
    OTHER = "other"


class CategoryClassification(BaseModel):
    """Schema for memory category classification."""
    category: MemoryCategory
    reasoning: str


async def categorize_memory(
    content: str,
    context: str,
    *,
    user_id: Annotated[str, InjectedToolArg],
) -> MemoryCategory:
    """Categorize a memory into personal, professional, or other."""
    llm = init_chat_model(model="claude-3-5-sonnet-20240620", model_provider="anthropic")
    
    categorization_prompt = f"""
    Analyze the following memory and categorize it as either 'personal', 'professional', or 'other'.

    Memory Content: {content}
    Memory Context: {context}

    Guidelines:
    - Personal: Family, friends, hobbies, personal interests, health, relationships, personal goals
    - Professional: Work, career, business, colleagues, professional skills, job-related information
    - Other: General knowledge, neutral information that doesn't clearly fit personal or professional categories

    Return your classification with reasoning.
    """
    
    result = await llm.with_structured_output(CategoryClassification).ainvoke([
        {"role": "user", "content": categorization_prompt}
    ])
    
    return result.category


async def upsert_memory(
    content: str,
    context: str,
    *,
    memory_id: Optional[uuid.UUID] = None,
    # Hide these arguments from the model.
    user_id: Annotated[str, InjectedToolArg],
    store: Annotated[BaseStore, InjectedToolArg],
):
    """Upsert a memory in the database with automatic categorization.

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
    # Categorize the memory
    category = await categorize_memory(content, context, user_id=user_id)
    
    mem_id = memory_id or uuid.uuid4()
    
    # Store memory with category in the namespace
    await store.aput(
        ("memories", user_id, category.value),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category.value},
    )
    return f"Stored {category.value} memory {mem_id}"


async def get_message_categories(
    messages: list,
    *,
    user_id: Annotated[str, InjectedToolArg],
) -> list[MemoryCategory]:
    """Determine the categories relevant to recent messages."""
    llm = init_chat_model(model="claude-3-5-sonnet-20240620", model_provider="anthropic")
    
    # Get the last few messages for context
    recent_messages = messages[-3:] if len(messages) >= 3 else messages
    message_content = "\n".join([f"- {msg.content}" for msg in recent_messages if hasattr(msg, 'content')])
    
    categorization_prompt = f"""
    Analyze the following conversation messages and determine which memory categories are most relevant:
    
    Recent Messages:
    {message_content}
    
    Available categories: personal, professional, other
    
    Return the categories that are most relevant to this conversation context.
    You can return multiple categories if the conversation spans different areas.
    """
    
    class RelevantCategories(BaseModel):
        categories: list[MemoryCategory]
        reasoning: str
    
    result = await llm.with_structured_output(RelevantCategories).ainvoke([
        {"role": "user", "content": categorization_prompt}
    ])
    
    return result.categories
