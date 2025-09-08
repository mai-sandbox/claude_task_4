#!/usr/bin/env python3
"""
Test script for the enhanced memory agent with categorization and user approval.
"""

import uuid
import asyncio
from src.memory_agent.graph import graph
from src.memory_agent.context import Context
from langgraph.types import Command


async def test_enhanced_memory_agent():
    """Test the enhanced memory agent functionality."""
    print("🧪 Testing Enhanced Memory Agent")
    print("=" * 50)
    
    # Create a test configuration
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4()),
        }
    }
    
    context = Context(user_id="test_user_123")
    
    # Test 1: Personal memory with approval
    print("\n📝 Test 1: Personal Memory with Approval")
    print("-" * 40)
    
    personal_input = {
        "messages": [
            {"role": "user", "content": "Hi! I love playing guitar and I have two cats named Whiskers and Shadow."}
        ]
    }
    
    try:
        result = await graph.ainvoke(personal_input, config, context=context)
        print(f"Result: {result}")
        
        # Check for interrupts
        if "__interrupt__" in result:
            print("🛑 Interrupt detected - waiting for user approval:")
            for interrupt_obj in result["__interrupt__"]:
                print(f"   {interrupt_obj.value}")
            
            print("\n✅ Simulating user approval (accepting)...")
            # Resume with acceptance
            approval_result = await graph.ainvoke(
                Command(resume="accept"), 
                config, 
                context=context
            )
            print(f"Approval result: {approval_result}")
        
    except Exception as e:
        print(f"❌ Error in Test 1: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 2: Professional memory with rejection
    print("\n📝 Test 2: Professional Memory with Rejection")  
    print("-" * 40)
    
    professional_input = {
        "messages": [
            {"role": "user", "content": "I work as a software engineer at TechCorp and I'm currently learning React."}
        ]
    }
    
    try:
        result = await graph.ainvoke(professional_input, config, context=context)
        print(f"Result: {result}")
        
        # Check for interrupts
        if "__interrupt__" in result:
            print("🛑 Interrupt detected - waiting for user approval:")
            for interrupt_obj in result["__interrupt__"]:
                print(f"   {interrupt_obj.value}")
            
            print("\n❌ Simulating user rejection...")
            # Resume with rejection
            rejection_result = await graph.ainvoke(
                Command(resume="reject"), 
                config, 
                context=context
            )
            print(f"Rejection result: {rejection_result}")
        
    except Exception as e:
        print(f"❌ Error in Test 2: {e}")
        import traceback
        traceback.print_exc()
    
    # Test 3: Test memory retrieval categorization
    print("\n📝 Test 3: Memory Retrieval Test")
    print("-" * 40)
    
    retrieval_input = {
        "messages": [
            {"role": "user", "content": "What do you know about my hobbies?"}
        ]
    }
    
    try:
        result = await graph.ainvoke(retrieval_input, config, context=context)
        print(f"Retrieval result: {result}")
    except Exception as e:
        print(f"❌ Error in Test 3: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ Enhanced Memory Agent Testing Complete!")


if __name__ == "__main__":
    asyncio.run(test_enhanced_memory_agent())