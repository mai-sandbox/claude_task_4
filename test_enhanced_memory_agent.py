"""Test script for the enhanced memory agent with categories and confirmation."""

import asyncio
from langchain_core.messages import HumanMessage
from src.memory_agent.graph import graph
from src.memory_agent.context import Context
from langgraph.store.memory import InMemoryStore


async def test_memory_agent():
    """Test the enhanced memory agent functionality."""
    print("Testing Enhanced Memory Agent")
    print("=" * 50)
    
    # Create a test context and store
    context = Context(user_id="test_user_123")
    store = InMemoryStore()
    
    # Test 1: Personal conversation
    print("\n1. Testing personal conversation categorization:")
    personal_messages = [
        HumanMessage(content="My family is planning a vacation to Italy next summer. We're all very excited about it!")
    ]
    
    try:
        result = await graph.ainvoke(
            {"messages": personal_messages},
            config={"configurable": context.__dict__, "store": store}
        )
        print(f"   Category detected: {result.get('conversation_category', 'unknown')}")
        print(f"   Messages: {len(result.get('messages', []))}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 2: Professional conversation  
    print("\n2. Testing professional conversation categorization:")
    professional_messages = [
        HumanMessage(content="I'm working on a new software project using Python and need to implement a REST API.")
    ]
    
    try:
        result = await graph.ainvoke(
            {"messages": professional_messages},
            config={"configurable": context.__dict__, "store": store}
        )
        print(f"   Category detected: {result.get('conversation_category', 'unknown')}")
        print(f"   Messages: {len(result.get('messages', []))}")
    except Exception as e:
        print(f"   Error: {e}")
    
    # Test 3: Other/General conversation
    print("\n3. Testing general conversation categorization:")
    other_messages = [
        HumanMessage(content="What's the weather like today? Can you tell me about the capital of France?")
    ]
    
    try:
        result = await graph.ainvoke(
            {"messages": other_messages},
            config={"configurable": context.__dict__, "store": store}
        )
        print(f"   Category detected: {result.get('conversation_category', 'unknown')}")
        print(f"   Messages: {len(result.get('messages', []))}")
    except Exception as e:
        print(f"   Error: {e}")
    
    print("\n" + "=" * 50)
    print("Test completed! Note: Full memory storage testing requires user interaction.")
    print("The agent will now prompt for confirmation before saving memories.")


if __name__ == "__main__":
    asyncio.run(test_memory_agent())