#!/usr/bin/env python3
"""Test the agent workflow using LangGraph development approach."""

import asyncio
import os
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

# Set environment
os.environ["ANTHROPIC_API_KEY"] = "test-key"

async def test_workflow():
    """Test the enhanced memory agent workflow."""
    print("🔄 Testing Enhanced Memory Agent Workflow")
    print("=" * 50)
    
    try:
        from src.memory_agent.graph import graph
        from src.memory_agent.context import Context
        
        # Create test context
        context = Context(
            user_id="test_user",
            model="anthropic/claude-3-5-sonnet-20241022"  
        )
        
        store = InMemoryStore()
        
        config = {
            "configurable": {
                "user_id": "test_user",
                "thread_id": "test-thread-1"
            }
        }
        
        # Test message that should trigger memory storage
        test_message = HumanMessage(
            content="Hi! I'm John and I work as a data scientist at Google. I love playing tennis on weekends."
        )
        
        print("📨 Sending test message...")
        print(f"💬 Message: {test_message.content}")
        
        # Create runtime configuration
        from langgraph.runtime import create_runtime
        
        print("🏃 Creating runtime...")
        runtime = create_runtime(graph, store=store)
        
        print("⚡ Invoking graph...")
        result = await runtime.ainvoke(
            {"messages": [test_message]},
            config=config,
            context=context
        )
        
        print(f"📤 Result: {result}")
        
        # Check if memories were created
        print("\n🔍 Checking stored memories...")
        for category in ["personal", "professional", "other"]:
            try:
                memories = await store.asearch(
                    ("memories", "test_user", category),
                    query="",
                    limit=10
                )
                print(f"📁 {category.title()} memories: {len(memories)}")
                for mem in memories:
                    print(f"  - {mem.key}: {mem.value}")
            except Exception as e:
                print(f"❌ Error searching {category} memories: {e}")
        
    except Exception as e:
        print(f"❌ Workflow test error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ Workflow test complete!")


if __name__ == "__main__":
    asyncio.run(test_workflow())