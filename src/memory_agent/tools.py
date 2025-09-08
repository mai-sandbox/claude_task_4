"""Define he agent's tools."""

import uuid
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore
from langchain.chat_models import init_chat_model

# Initialize LLM for category classification
_classification_llm = None

def get_classification_llm():
    """Get or initialize the classification LLM."""
    global _classification_llm
    if _classification_llm is None:
        _classification_llm = init_chat_model("claude-3-5-sonnet-20240620", model_provider="anthropic")
    return _classification_llm

async def classify_memory_category(content: str, context: str) -> str:
    """Classify a memory into personal, professional, or other category.
    
    Args:
        content: The main content of the memory
        context: Additional context for the memory
        
    Returns:
        One of: "personal", "professional", "other"
    """
    llm = get_classification_llm()
    
    classification_prompt = f"""Classify the following memory content into one of these categories: personal, professional, or other.

Memory Content: {content}
Memory Context: {context}

Rules:
- "personal": Personal life, family, friends, hobbies, personal preferences, health, personal goals
- "professional": Work, career, business, professional skills, workplace relationships, job-related activities
- "other": General knowledge, facts, or content that doesn't fit personal or professional categories

Respond with only the category name: personal, professional, or other"""

    response = await llm.ainvoke([{"role": "user", "content": classification_prompt}])
    category = response.content.strip().lower()
    
    # Ensure valid category
    if category not in ["personal", "professional", "other"]:
        return "other"
    
    return category

async def upsert_memory(
    content: str,
    context: str,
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
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    # Classify the memory category
    category = await classify_memory_category(content, context)
    
    mem_id = memory_id or uuid.uuid4()
    
    # Store memory with category in the namespace
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored {category} memory {mem_id}"

async def classify_message_category(messages: list) -> str:
    """Classify the category of recent messages to determine which memories to retrieve.
    
    Args:
        messages: List of recent messages
        
    Returns:
        One of: "personal", "professional", "other", or "all" if mixed/unclear
    """
    if not messages:
        return "all"
    
    llm = get_classification_llm()
    
    # Get the text content from messages
    message_text = "\n".join([
        msg.content if hasattr(msg, 'content') else str(msg)
        for msg in messages[-3:]  # Look at last 3 messages
    ])
    
    classification_prompt = f"""Analyze the following conversation messages and determine which category of memories would be most relevant to retrieve: personal, professional, or other.

Recent Messages:
{message_text}

Rules:
- "personal": If the conversation is about personal life, family, friends, hobbies, personal preferences, health, personal goals
- "professional": If the conversation is about work, career, business, professional skills, workplace relationships, job-related activities
- "other": If the conversation is about general knowledge, facts, or content that doesn't fit personal or professional categories
- "all": If the conversation is mixed or unclear which category would be most relevant

Respond with only the category name: personal, professional, other, or all"""

    response = await llm.ainvoke([{"role": "user", "content": classification_prompt}])
    category = response.content.strip().lower()
    
    # Ensure valid category
    if category not in ["personal", "professional", "other", "all"]:
        return "all"
    
    return category
