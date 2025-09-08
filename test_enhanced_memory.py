#!/usr/bin/env python3
"""Test script for the enhanced memory agent with categorization and approval."""

import asyncio
import os
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

# Import our enhanced memory agent components
from src.memory_agent.graph import graph
from src.memory_agent.context import Context
from src.memory_agent.state import State

async def test_enhanced_memory_agent():
    """Test the enhanced memory agent functionality."""
    
    # Create an in-memory store for testing
    store = InMemoryStore()
    
    # Test 1: Personal memory
    print("=== Test 1: Personal memory ===")
    state = State(messages=[HumanMessage(content="I love playing guitar in my free time. It helps me relax after work.")])
    
    try:
        result = await graph.ainvoke(
            state, 
            config={
                "configurable": {
                    "thread_id": "test_1", 
                    "user_id": "test_user",
                    "model": "anthropic/claude-3-5-sonnet-20240620"
                },
                "store": store
            }
        )
        print(f"Personal memory test result: {result['messages'][-1].content if result['messages'] else 'No messages'}")
    except Exception as e:
        print(f"Personal memory test error: {e}")
    
    # Test 2: Professional memory  
    print("\n=== Test 2: Professional memory ===")
    state = State(messages=[HumanMessage(content="I'm working on a Python machine learning project at work. We're using scikit-learn for classification.")])
    
    try:
        result = await graph.ainvoke(
            state,
            config={
                "configurable": {
                    "thread_id": "test_2",
                    "user_id": "test_user", 
                    "model": "anthropic/claude-3-5-sonnet-20240620"
                },
                "store": store
            }
        )
        print(f"Professional memory test result: {result['messages'][-1].content if result['messages'] else 'No messages'}")
    except Exception as e:
        print(f"Professional memory test error: {e}")
    
    # Test 3: Check memory retrieval by category
    print("\n=== Test 3: Memory retrieval ===")
    state = State(messages=[HumanMessage(content="What do you remember about my hobbies?")])
    
    try:
        result = await graph.ainvoke(
            state,
            config={
                "configurable": {
                    "thread_id": "test_3",
                    "user_id": "test_user",
                    "model": "anthropic/claude-3-5-sonnet-20240620"
                },
                "store": store
            }
        )
        print(f"Memory retrieval test result: {result['messages'][-1].content if result['messages'] else 'No messages'}")
    except Exception as e:
        print(f"Memory retrieval test error: {e}")

    print("\n=== Tests completed ===")

if __name__ == "__main__":
    # Make sure we have the required API key
    if not os.getenv("ANTHROPIC_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        print("Warning: No API key found. Setting test key...")
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    asyncio.run(test_enhanced_memory_agent())