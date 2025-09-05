"""Define the agent's tools."""

import uuid
from typing import Annotated, Optional, Literal

from langchain_core.tools import InjectedToolArg
from langgraph.store.base import BaseStore
from langchain.chat_models import init_chat_model

# Initialize LLM for category classification
_category_llm = None

def get_category_llm():
    global _category_llm
    if _category_llm is None:
        _category_llm = init_chat_model()
    return _category_llm


async def classify_memory_category(content: str, context: str) -> Literal["personal", "professional", "other"]:
    """Classify memory content into personal, professional, or other categories."""
    llm = get_category_llm()
    
    classification_prompt = f"""
    Analyze the following memory content and context to determine if it falls into one of these categories:
    - personal: Personal life, family, hobbies, health, relationships, personal preferences
    - professional: Work, career, business, skills, education, professional goals
    - other: General knowledge, facts, or information that doesn't clearly fit personal or professional
    
    Content: {content}
    Context: {context}
    
    Respond with only one word: "personal", "professional", or "other"
    """
    
    response = await llm.ainvoke([{"role": "user", "content": classification_prompt}])
    category = response.content.strip().lower()
    
    # Ensure valid category
    if category not in ["personal", "professional", "other"]:
        category = "other"
    
    return category


async def classify_conversation_category(messages: list) -> Literal["personal", "professional", "other"]:
    """Classify the current conversation to determine which category of memories to retrieve."""
    llm = get_category_llm()
    
    # Get the last few messages for context
    recent_messages = messages[-3:] if len(messages) > 3 else messages
    conversation_text = "\n".join([
        f"{msg.type}: {msg.content}" for msg in recent_messages 
        if hasattr(msg, 'content') and msg.content
    ])
    
    classification_prompt = f"""
    Analyze the following conversation to determine what category of memories would be most relevant:
    - personal: Personal life, family, hobbies, health, relationships, personal preferences
    - professional: Work, career, business, skills, education, professional goals  
    - other: General knowledge, facts, or information that doesn't clearly fit personal or professional
    
    Recent conversation:
    {conversation_text}
    
    Based on the conversation topic, which category of memories would be most helpful to retrieve?
    Respond with only one word: "personal", "professional", or "other"
    """
    
    response = await llm.ainvoke([{"role": "user", "content": classification_prompt}])
    category = response.content.strip().lower()
    
    # Ensure valid category
    if category not in ["personal", "professional", "other"]:
        category = "other"
    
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
    
    # Request user confirmation before saving
    import sys
    print(f"\n--- Memory Save Request ---", file=sys.stderr)
    print(f"Content: {content}", file=sys.stderr)
    print(f"Context: {context}", file=sys.stderr)
    print(f"Category: {category}", file=sys.stderr)
    print("Do you want to save this memory? Type 'accept' to save, anything else to reject:", file=sys.stderr)
    
    try:
        user_input = input().strip().lower()
    except (EOFError, KeyboardInterrupt):
        return f"Memory save rejected - no user input received"
    
    if user_input != 'accept':
        return f"Memory save rejected by user"
    
    mem_id = memory_id or uuid.uuid4()
    await store.aput(
        ("memories", user_id, category),
        key=str(mem_id),
        value={"content": content, "context": context, "category": category},
    )
    return f"Stored memory {mem_id} in category '{category}'"


async def retrieve_memories_by_category(
    user_id: str,
    store: BaseStore,
    query: str,
    category: Optional[str] = None,
    limit: int = 10
):
    """Retrieve memories by category. If category is None, search all categories."""
    if category:
        # Search specific category
        memories = await store.asearch(
            ("memories", user_id, category),
            query=query,
            limit=limit,
        )
    else:
        # Search all categories
        all_memories = []
        for cat in ["personal", "professional", "other"]:
            cat_memories = await store.asearch(
                ("memories", user_id, cat),
                query=query,
                limit=limit // 3 + 1,  # Distribute limit across categories
            )
            all_memories.extend(cat_memories)
        
        # Sort by relevance score and limit
        memories = sorted(all_memories, key=lambda m: m.score or 0, reverse=True)[:limit]
    
    return memories
