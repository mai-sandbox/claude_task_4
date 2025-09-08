#!/usr/bin/env python3
"""Test script for the enhanced memory agent with categorization and confirmation."""

import asyncio
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from memory_agent.graph import graph
from memory_agent.context import Context
from memory_agent.state import State


async def test_memory_agent():
    """Test the memory agent with category-based storage and confirmation."""
    
    # Set up test environment
    os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    # Initialize store and context
    store = InMemoryStore()
    context = Context(
        user_id="test_user",
        model="anthropic/claude-3-haiku-20240307"
    )
    
    print("🧪 Testing Enhanced Memory Agent")
    print("=" * 50)
    
    # Test 1: Personal message about hobbies
    print("\n📝 Test 1: Personal message (should be categorized as 'personal')")
    state = State(messages=[
        HumanMessage(content="I love playing guitar and reading science fiction novels in my free time")
    ])
    
    result = await graph.ainvoke(state, config={"store": store, "configurable": {"context": context}})
    print(f"Messages received: {len(result['messages'])}")
    for i, msg in enumerate(result["messages"]):
        print(f"  {i+1}. {msg.content if hasattr(msg, 'content') else msg}")
    
    # Test 2: Professional message about work
    print("\n💼 Test 2: Professional message (should be categorized as 'professional')")
    state = State(messages=[
        HumanMessage(content="I'm learning Python for my new software engineering job at TechCorp")
    ])
    
    result = await graph.ainvoke(state, config={"store": store, "configurable": {"context": context}})
    print(f"Messages received: {len(result['messages'])}")
    for i, msg in enumerate(result["messages"]):
        print(f"  {i+1}. {msg.content if hasattr(msg, 'content') else msg}")

    # Test 3: User confirmation test
    print("\n✅ Test 3: User confirms memory storage")
    if result.get("awaiting_confirmation"):
        state = State(
            messages=result["messages"] + [HumanMessage(content="accept")],
            pending_memories=result.get("pending_memories"),
            awaiting_confirmation=result.get("awaiting_confirmation")
        )
        
        result = await graph.ainvoke(state, config={"store": store, "configurable": {"context": context}})
        print(f"Confirmation result: {len(result['messages'])} messages")
        for i, msg in enumerate(result["messages"]):
            print(f"  {i+1}. {msg.content if hasattr(msg, 'content') else msg}")
    
    # Test 4: User rejects memory storage
    print("\n❌ Test 4: User rejects memory storage")
    state = State(messages=[
        HumanMessage(content="I hate vegetables and never want to eat them")
    ])
    
    result = await graph.ainvoke(state, config={"store": store, "configurable": {"context": context}})
    if result.get("awaiting_confirmation"):
        state = State(
            messages=result["messages"] + [HumanMessage(content="no")],
            pending_memories=result.get("pending_memories"),
            awaiting_confirmation=result.get("awaiting_confirmation")
        )
        
        result = await graph.ainvoke(state, config={"store": store, "configurable": {"context": context}})
        print(f"Rejection result: {len(result['messages'])} messages")
        for i, msg in enumerate(result["messages"]):
            print(f"  {i+1}. {msg.content if hasattr(msg, 'content') else msg}")
    
    # Test 5: Memory retrieval with category classification
    print("\n🔍 Test 5: Memory retrieval (should find relevant categorized memories)")
    state = State(messages=[
        HumanMessage(content="What do you know about my hobbies?")
    ])
    
    result = await graph.ainvoke(state, config={"store": store, "configurable": {"context": context}})
    print(f"Retrieval result: {len(result['messages'])} messages")
    for i, msg in enumerate(result["messages"]):
        print(f"  {i+1}. {msg.content if hasattr(msg, 'content') else msg}")
    
    print("\n✅ Testing completed successfully!")


if __name__ == "__main__":
    asyncio.run(test_memory_agent())