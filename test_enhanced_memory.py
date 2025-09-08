#!/usr/bin/env python3
"""Test the enhanced memory agent with categorization and user confirmation."""

import asyncio
import os
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

# Import our enhanced graph
from src.memory_agent.graph import graph
from src.memory_agent.context import Context


async def test_enhanced_memory():
    """Test the enhanced memory functionality."""
    print("🧠 Testing Enhanced Memory Agent")
    print("=" * 50)
    
    # Create an in-memory store for testing
    store = InMemoryStore()
    
    # Test context
    context = Context(
        user_id="test_user",
        model="anthropic/claude-3-5-sonnet-20241022"
    )
    
    config = {
        "configurable": {
            "thread_id": "test-thread",
            "user_id": context.user_id
        }
    }
    
    # Test 1: Personal memory
    print("\n📝 Test 1: Personal Memory")
    print("-" * 30)
    
    personal_msg = HumanMessage(content="I love playing guitar and I practice every evening after work. It helps me relax.")
    
    try:
        # Simulate the enhanced workflow
        async for event in graph.astream(
            {"messages": [personal_msg]},
            config=config,
            store=store,
            stream_mode="updates"
        ):
            print(f"Event: {event}")
            
            # Check for interrupt (user confirmation request)
            if "__interrupt__" in event:
                print(f"🔔 Interrupt detected: {event['__interrupt__']}")
                # Simulate user accepting the memory
                print("👤 User response: accept")
                break
                
    except Exception as e:
        print(f"❌ Error in personal memory test: {e}")
    
    # Test 2: Professional memory  
    print("\n💼 Test 2: Professional Memory")
    print("-" * 30)
    
    work_msg = HumanMessage(content="I'm a software engineer at TechCorp and I'm working on a machine learning project with Python and TensorFlow.")
    
    try:
        async for event in graph.astream(
            {"messages": [work_msg]},
            config=config,
            store=store,
            stream_mode="updates"
        ):
            print(f"Event: {event}")
            
            if "__interrupt__" in event:
                print(f"🔔 Interrupt detected: {event['__interrupt__']}")
                print("👤 User response: accept")
                break
                
    except Exception as e:
        print(f"❌ Error in professional memory test: {e}")
    
    # Test 3: Memory rejection
    print("\n🚫 Test 3: Memory Rejection")
    print("-" * 30)
    
    reject_msg = HumanMessage(content="I really enjoy reading science fiction novels in my free time.")
    
    try:
        async for event in graph.astream(
            {"messages": [reject_msg]},
            config=config,
            store=store,
            stream_mode="updates"
        ):
            print(f"Event: {event}")
            
            if "__interrupt__" in event:
                print(f"🔔 Interrupt detected: {event['__interrupt__']}")
                print("👤 User response: reject")
                break
                
    except Exception as e:
        print(f"❌ Error in rejection test: {e}")
    
    # Test 4: Memory retrieval by category
    print("\n🔍 Test 4: Category-based Memory Retrieval")
    print("-" * 30)
    
    try:
        # Search for personal memories
        personal_memories = await store.asearch(
            ("memories", "test_user", "personal"),
            query="guitar music",
            limit=5
        )
        print(f"📁 Personal memories found: {len(personal_memories)}")
        for mem in personal_memories:
            print(f"  - {mem.value}")
        
        # Search for professional memories
        work_memories = await store.asearch(
            ("memories", "test_user", "professional"), 
            query="software engineering",
            limit=5
        )
        print(f"💼 Professional memories found: {len(work_memories)}")
        for mem in work_memories:
            print(f"  - {mem.value}")
            
    except Exception as e:
        print(f"❌ Error in memory retrieval test: {e}")
    
    print("\n✅ Enhanced Memory Agent Testing Complete!")


if __name__ == "__main__":
    # Set up environment
    os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    # Run the test
    asyncio.run(test_enhanced_memory())