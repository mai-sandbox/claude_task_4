#!/usr/bin/env python3
"""Test script for the enhanced memory agent functionality."""

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from memory_agent.graph import graph
from memory_agent.context import Context


async def test_enhanced_memory_agent():
    """Test the enhanced memory agent with category-based storage and confirmation."""
    
    print("Testing Enhanced Memory Agent...")
    print("=" * 50)
    
    # Setup
    store = InMemoryStore()
    context = Context(
        user_id="test_user",
        model="anthropic/claude-3-5-sonnet-20240620"
    )
    
    # Test 1: Personal memory request
    print("\nTest 1: Personal memory conversation")
    print("-" * 30)
    
    config = {"store": store}
    
    # Start a conversation that should trigger personal memory
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="I love hiking on weekends and just discovered a great trail near my home.")]},
        config=config,
        context=context
    )
    
    print(f"Assistant response: {result['messages'][-1].content}")
    
    # Test 2: Check memory categorization
    print("\nTest 2: Professional memory conversation")
    print("-" * 30)
    
    result2 = await graph.ainvoke(
        {"messages": [HumanMessage(content="I'm a software engineer at a tech startup and I've been working on machine learning projects.")]},
        config=config,
        context=context
    )
    
    print(f"Assistant response: {result2['messages'][-1].content}")
    
    # Test 3: Memory retrieval based on category
    print("\nTest 3: Testing category-aware retrieval")
    print("-" * 30)
    
    # First, let's check what's stored in memory
    print("Checking stored memories...")
    memories = await store.alist(("memories", "test_user"))
    print(f"Found {len(memories)} memory namespaces")
    
    for memory_key in memories:
        print(f"Memory namespace: {memory_key}")
        items = await store.alist(("memories", "test_user", memory_key.split(',')[2]))
        print(f"  Items: {len(items)}")
    
    print("\nEnhanced Memory Agent test completed!")
    
    return True


if __name__ == "__main__":
    # Set a test API key to avoid errors
    os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    try:
        result = asyncio.run(test_enhanced_memory_agent())
        print(f"\nTest result: {'PASSED' if result else 'FAILED'}")
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()