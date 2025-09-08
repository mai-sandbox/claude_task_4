#!/usr/bin/env python3
"""Direct test of the enhanced memory tools."""

import asyncio
import os
import uuid
from langgraph.store.memory import InMemoryStore

# Set environment
os.environ["ANTHROPIC_API_KEY"] = "test-key"

async def test_tools_directly():
    """Test the enhanced memory tools directly."""
    print("🔧 Testing Enhanced Memory Tools Directly")
    print("=" * 50)
    
    try:
        from src.memory_agent.tools import categorize_and_upsert_memory, MemoryCategory
        
        # Create test store
        store = InMemoryStore()
        user_id = "test_user"
        
        # Test 1: Store personal memory
        print("\n📝 Test 1: Storing Personal Memory")
        print("-" * 30)
        
        personal_result = await categorize_and_upsert_memory(
            content="User loves playing guitar and practices every evening",
            context="Mentioned while discussing hobbies and relaxation",
            category="personal",
            user_id=user_id,
            store=store
        )
        print(f"✅ Personal memory stored: {personal_result}")
        
        # Test 2: Store professional memory  
        print("\n💼 Test 2: Storing Professional Memory")
        print("-" * 30)
        
        work_result = await categorize_and_upsert_memory(
            content="User works as software engineer at TechCorp on ML projects",
            context="Mentioned during career discussion",
            category="professional", 
            user_id=user_id,
            store=store
        )
        print(f"✅ Professional memory stored: {work_result}")
        
        # Test 3: Store other memory
        print("\n🔖 Test 3: Storing Other Memory")
        print("-" * 30)
        
        other_result = await categorize_and_upsert_memory(
            content="User prefers tea over coffee",
            context="Food and beverage preferences",
            category="other",
            user_id=user_id,
            store=store
        )
        print(f"✅ Other memory stored: {other_result}")
        
        # Test 4: Search memories by category
        print("\n🔍 Test 4: Searching Memories by Category")
        print("-" * 30)
        
        for category in ["personal", "professional", "other"]:
            memories = await store.asearch(
                ("memories", user_id, category),
                query="user",
                limit=10
            )
            print(f"📁 {category.title()} memories found: {len(memories)}")
            for mem in memories:
                print(f"  - Key: {mem.key}")
                print(f"    Content: {mem.value.get('content', 'N/A')}")
                print(f"    Category: {mem.value.get('category', 'N/A')}")
        
        # Test 5: Test MemoryCategory model
        print("\n🏷️ Test 5: Testing Category Classification Model")
        print("-" * 30)
        
        test_categories = [
            MemoryCategory(category="personal", reasoning="About family relationships"),
            MemoryCategory(category="professional", reasoning="About work and career"),
            MemoryCategory(category="other", reasoning="General preferences")
        ]
        
        for cat in test_categories:
            print(f"✅ Category: {cat.category}, Reasoning: {cat.reasoning}")
        
        print("\n🎯 Test 6: Cross-category Search Simulation")
        print("-" * 30)
        
        # Simulate searching across multiple categories
        all_memories = []
        for category in ["personal", "professional"]:
            memories = await store.asearch(
                ("memories", user_id, category),
                query="user",
                limit=5
            )
            all_memories.extend(memories)
        
        print(f"🔍 Cross-category search found: {len(all_memories)} memories")
        
    except Exception as e:
        print(f"❌ Tools test error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ Direct tools testing complete!")


if __name__ == "__main__":
    asyncio.run(test_tools_directly())