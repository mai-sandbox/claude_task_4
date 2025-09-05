#!/usr/bin/env python3
"""Test script for the categorized memory agent."""

import asyncio
import os
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.memory_agent.graph import graph
from src.memory_agent.context import Context


async def test_memory_agent():
    """Test the enhanced memory agent with categorization."""
    
    # Configure the context
    context = Context(
        user_id="test_user",
        model="anthropic/claude-3-5-sonnet-20241022"
    )
    
    config = {
        "configurable": {
            "thread_id": "test_thread_1",
        },
        "context": context
    }
    
    print("🤖 Testing Enhanced Memory Agent with Categories")
    print("=" * 50)
    
    # Test 1: Personal conversation
    print("\n📝 Test 1: Personal conversation")
    messages = [HumanMessage(content="I love playing guitar and I'm learning jazz. My favorite song right now is Autumn Leaves.")]
    
    result = await graph.ainvoke({"messages": messages}, config=config)
    
    # Check if there's an interrupt for memory approval
    if "__interrupt__" in result:
        interrupt_info = result["__interrupt__"][0]
        print(f"💬 Memory approval requested: {interrupt_info.value}")
        
        # Test accepting the memory
        print("✅ Accepting memory...")
        result = await graph.ainvoke(Command(resume="accept"), config=config)
        print(f"📊 Result: {result}")
    
    print("\n" + "="*50)
    
    # Test 2: Professional conversation
    print("\n📝 Test 2: Professional conversation")
    messages = [HumanMessage(content="I work as a software engineer at a tech startup. We're building an AI-powered project management tool.")]
    
    result = await graph.ainvoke({"messages": messages}, config=config)
    
    if "__interrupt__" in result:
        interrupt_info = result["__interrupt__"][0]
        print(f"💬 Memory approval requested: {interrupt_info.value}")
        
        # Test rejecting the memory
        print("❌ Rejecting memory...")
        result = await graph.ainvoke(Command(resume="reject"), config=config)
        print(f"📊 Result: {result}")
    
    print("\n" + "="*50)
    
    # Test 3: Mixed conversation that should retrieve relevant memories
    print("\n📝 Test 3: Mixed conversation (should retrieve relevant memories)")
    messages = [HumanMessage(content="I'm thinking about starting a music streaming app. What do you think?")]
    
    result = await graph.ainvoke({"messages": messages}, config=config)
    print(f"📊 Final result: {result}")
    
    print("\n🎉 Tests completed!")


if __name__ == "__main__":
    # Set environment variables if not already set
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("⚠️  Warning: ANTHROPIC_API_KEY not set. Using test key for demo.")
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
    
    asyncio.run(test_memory_agent())