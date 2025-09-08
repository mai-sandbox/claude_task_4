"""Define he agent's tools."""

import uuid
from typing import Annotated, Optional, Literal, List

from langchain.chat_models import init_chat_model
from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore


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
    """Upsert a memory in the database.

    If a memory conflicts with an existing one, then just UPDATE the
    existing one by passing in memory_id - don't create two memories
    that are the same. If the user corrects a memory, UPDATE it.

    Args:
        content: The main content of the memory. For example:
            "User expressed interest in learning about French."
        context: Additional context for the memory. For example:
            "This was mentioned while discussing career options in Europe."
        category: The category of the memory. Must be one of:
            - "personal": Personal life, hobbies, family, relationships, health, personal preferences
            - "professional": Work, career, business, education, skills, professional relationships
            - "other": General knowledge, facts, or information that doesn't clearly fit personal or professional
        memory_id: ONLY PROVIDE IF UPDATING AN EXISTING MEMORY.
        The memory to overwrite.
    """
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored memory {mem_id} in category '{category}'"


async def categorize_message(messages: List[str]) -> str:
    """Determine the category (personal, professional, other) of the given messages.
    
    Args:
        messages: List of message content strings to categorize
        
    Returns:
        The determined category: 'personal', 'professional', or 'other'
    """
    llm = init_chat_model("claude-3-5-sonnet-20241022", model_provider="anthropic")
    
    system_prompt = """You are a message categorization expert. Analyze the given messages and determine if they are:

- "personal": About personal life, hobbies, family, relationships, health, personal preferences, personal experiences
- "professional": About work, career, business, education, skills, professional relationships, job-related topics
- "other": General knowledge, facts, or information that doesn't clearly fit personal or professional categories

Respond with only one word: "personal", "professional", or "other"."""

    user_content = "Messages to categorize:\n" + "\n".join(messages)
    
    response = await llm.ainvoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ])
    
    category = response.content.strip().lower()
    if category not in ["personal", "professional", "other"]:
        return "other"
    return category


async def get_memories_by_category(
    user_id: str, 
    category: str, 
    query: str, 
    store: BaseStore,
    limit: int = 10
) -> List:
    """Retrieve memories from a specific category for a user.
    
    Args:
        user_id: The user ID
        category: The memory category to search in
        query: The search query string
        store: The store instance
        limit: Maximum number of memories to return
        
    Returns:
        List of relevant memories from the specified category
    """
    memories = await store.asearch(
        ("memories", user_id, category),
        query=query,
        limit=limit,
    )
    return memories
