#!/usr/bin/env python3
"""Test script for enhanced memory agent functionality."""

import asyncio
import os
from langchain_core.messages import HumanMessage

# Test the enhanced memory agent
async def test_enhanced_memory():
    """Test the enhanced memory agent with categories and confirmation."""
    from memory_agent.graph import graph
    from memory_agent.context import Context
    from memory_agent.state import State
    from memory_agent.tools import MemoryCategory, determine_memory_category
    
    # Test category determination
    print("Testing category determination...")
    
    # Test professional category
    professional_content = "I have a meeting with my boss tomorrow about the new project."
    professional_context = "Work discussion"
    prof_category = await determine_memory_category(professional_content, professional_context)
    print(f"Professional test: {prof_category} (expected: PROFESSIONAL)")
    
    # Test personal category
    personal_content = "My family is planning a vacation to the beach next summer."
    personal_context = "Family discussion"
    personal_category = await determine_memory_category(personal_content, personal_context)
    print(f"Personal test: {personal_category} (expected: PERSONAL)")
    
    # Test other category
    other_content = "The weather is nice today."
    other_context = "General observation"
    other_category = await determine_memory_category(other_content, other_context)
    print(f"Other test: {other_category} (expected: OTHER)")
    
    print("\nCategory determination tests completed!")
    
    # Test graph workflow
    print("\nTesting enhanced memory agent workflow...")
    
    from langgraph.store.memory import InMemoryStore
    
    context = Context(user_id="test_user")
    store = InMemoryStore()
    
    # Test with professional message
    result = await graph.ainvoke(
        State(messages=[HumanMessage(content="I got promoted to senior engineer at work!")]),
        {"configurable": {"user_id": "test_user"}, "store": store},
        context=context
    )
    
    print("Professional memory test result:")
    print(f"Messages: {len(result['messages'])}")
    if result['messages']:
        print(f"Last message: {result['messages'][-1].content[:100]}...")
    print(f"Awaiting confirmation: {result.get('awaiting_confirmation', False)}")
    print(f"Has pending memory: {result.get('pending_memory') is not None}")
    
    # Test with personal message
    result2 = await graph.ainvoke(
        State(messages=[HumanMessage(content="My dog learned a new trick today!")]),
        {"configurable": {"user_id": "test_user"}, "store": store},
        context=context
    )
    
    print("\nPersonal memory test result:")
    print(f"Messages: {len(result2['messages'])}")
    if result2['messages']:
        print(f"Last message: {result2['messages'][-1].content[:100]}...")
    print(f"Awaiting confirmation: {result2.get('awaiting_confirmation', False)}")
    print(f"Has pending memory: {result2.get('pending_memory') is not None}")
    
    print("\nMemory agent workflow tests completed!")


if __name__ == "__main__":
    # Set test API key if not already set
    if not os.getenv("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    asyncio.run(test_enhanced_memory())