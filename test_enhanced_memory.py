#!/usr/bin/env python3
"""Test script for the enhanced memory agent functionality."""

import asyncio
import os
import sys
from pathlib import Path

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from memory_agent.graph import graph
from memory_agent.context import Context
from langgraph.store.memory import InMemoryStore


async def test_enhanced_memory_agent():
    """Test the enhanced memory agent with category classification and user interrupts."""
    print("🧠 Testing Enhanced Memory Agent")
    print("=" * 50)
    
    # Initialize store and context
    store = InMemoryStore()
    context = Context(user_id="test_user_123")
    
    # Test case 1: Personal memory
    print("\n📝 Test 1: Personal Memory Classification")
    result = await graph.ainvoke(
        {"messages": [{"role": "human", "content": "My wife Sarah loves cooking Italian food and we just celebrated our 5th anniversary last week."}]},
        config={"configurable": {"store": store, "user_id": context.user_id, "model": context.model}}
    )
    
    print("Response:", result.get("messages", [])[-1].content if result.get("messages") else "No response")
    print("Awaiting confirmation:", result.get("awaiting_memory_confirmation", False))
    print("Pending memories:", len(result.get("pending_memories", []) or []))
    
    # Test accepting the memory
    if result.get("awaiting_memory_confirmation"):
        print("\n✅ Accepting the memory...")
        confirm_result = await graph.ainvoke(
            {"messages": result["messages"] + [{"role": "human", "content": "accept"}]},
            {"store": store, "context": context},
            {"state": result}
        )
        print("Confirmation response:", confirm_result.get("messages", [])[-1].content if confirm_result.get("messages") else "No response")
    
    # Test case 2: Professional memory
    print("\n\n📝 Test 2: Professional Memory Classification")
    result2 = await graph.ainvoke(
        {"messages": [{"role": "human", "content": "I work as a software engineer at TechCorp and I'm currently working on a machine learning project with a deadline next month."}]},
        {"store": store, "context": context}
    )
    
    print("Response:", result2.get("messages", [])[-1].content if result2.get("messages") else "No response")
    print("Awaiting confirmation:", result2.get("awaiting_memory_confirmation", False))
    
    # Test rejecting the memory
    if result2.get("awaiting_memory_confirmation"):
        print("\n❌ Rejecting the memory...")
        reject_result = await graph.ainvoke(
            {"messages": result2["messages"] + [{"role": "human", "content": "no thanks"}]},
            {"store": store, "context": context},
            {"state": result2}
        )
        print("Rejection response:", reject_result.get("messages", [])[-1].content if reject_result.get("messages") else "No response")
    
    # Test case 3: Memory retrieval
    print("\n\n📝 Test 3: Category-based Memory Retrieval")
    retrieval_result = await graph.ainvoke(
        {"messages": [{"role": "human", "content": "Tell me about my personal life"}]},
        {"store": store, "context": context}
    )
    
    print("Retrieval response:", retrieval_result.get("messages", [])[-1].content if retrieval_result.get("messages") else "No response")
    
    print("\n🎉 Tests completed!")


if __name__ == "__main__":
    # Set test API key
    os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    try:
        asyncio.run(test_enhanced_memory_agent())
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()