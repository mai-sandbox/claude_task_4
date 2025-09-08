#!/usr/bin/env python3
"""Simple test script for enhanced memory agent components."""

import asyncio
import os
from langgraph.store.memory import InMemoryStore

# Import our enhanced memory agent components
from src.memory_agent.tools import determine_memory_category, upsert_memory, MemoryCategory

async def test_memory_components():
    """Test individual memory components."""
    
    # Create an in-memory store for testing
    store = InMemoryStore()
    user_id = "test_user"
    
    print("=== Testing Category Determination ===")
    
    # Test personal category
    try:
        personal_msg = "I love playing guitar and spending time with my family on weekends"
        category = await determine_memory_category(personal_msg, user_id=user_id)
        print(f"Personal message category: {category}")
    except Exception as e:
        print(f"Personal category test error: {e}")
    
    # Test professional category
    try:
        professional_msg = "I'm leading a software development team working on microservices architecture"
        category = await determine_memory_category(professional_msg, user_id=user_id)
        print(f"Professional message category: {category}")
    except Exception as e:
        print(f"Professional category test error: {e}")
    
    # Test other category
    try:
        other_msg = "The weather has been quite nice lately"
        category = await determine_memory_category(other_msg, user_id=user_id)
        print(f"Other message category: {category}")
    except Exception as e:
        print(f"Other category test error: {e}")
    
    print("\n=== Testing Memory Storage ===")
    
    # Test memory storage with categories
    try:
        # Store personal memory
        result1 = await upsert_memory(
            content="User enjoys playing guitar",
            context="Mentioned as a hobby during conversation",
            category="personal",
            user_id=user_id,
            store=store
        )
        print(f"Personal memory storage: {result1}")
        
        # Store professional memory
        result2 = await upsert_memory(
            content="User leads a software development team",
            context="Discussed work responsibilities",
            category="professional", 
            user_id=user_id,
            store=store
        )
        print(f"Professional memory storage: {result2}")
        
    except Exception as e:
        print(f"Memory storage test error: {e}")
    
    print("\n=== Testing Memory Retrieval by Category ===")
    
    # Test memory retrieval
    try:
        # Retrieve personal memories
        personal_memories = await store.asearch(
            ("memories", user_id, "personal"),
            query="hobbies",
            limit=5
        )
        print(f"Personal memories found: {len(personal_memories)}")
        for mem in personal_memories:
            print(f"  - {mem.value}")
        
        # Retrieve professional memories
        professional_memories = await store.asearch(
            ("memories", user_id, "professional"),
            query="work",
            limit=5
        )
        print(f"Professional memories found: {len(professional_memories)}")
        for mem in professional_memories:
            print(f"  - {mem.value}")
            
    except Exception as e:
        print(f"Memory retrieval test error: {e}")
    
    print("\n=== Component Tests Completed ===")

if __name__ == "__main__":
    # Set test API key if needed
    if not os.getenv("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    asyncio.run(test_memory_components())