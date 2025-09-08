#!/usr/bin/env python3
"""
Test the enhanced memory agent functionality.
"""

import asyncio
from langchain_core.messages import HumanMessage
from src.memory_agent.graph import graph
from src.memory_agent.context import Context


async def test_memory_agent():
    """Test the enhanced memory agent with categories and confirmation."""
    
    print("🧪 Testing Enhanced Memory Agent")
    print("=" * 50)
    
    # Create context
    context = Context(
        user_id="test_user",
        model="anthropic/claude-3-5-sonnet-20240620"
    )
    
    # Test configuration with store
    from langgraph.store.memory import InMemoryStore
    store = InMemoryStore()
    
    config = {
        "configurable": {
            "thread_id": "test_thread",
            "context": context
        },
        "store": store
    }
    
    print("\n1. Testing category classification and memory retrieval...")
    
    # First conversation - personal topic
    personal_message = HumanMessage(content="I love hiking in the mountains on weekends. It's my favorite way to relax.")
    
    print(f"Input: {personal_message.content}")
    
    # Process the message
    try:
        result = await graph.ainvoke(
            {"messages": [personal_message]}, 
            config=config
        )
        
        print(f"✅ Personal conversation processed")
        if result.get("messages"):
            latest_message = result["messages"][-1]
            if hasattr(latest_message, 'content'):
                print(f"Response: {latest_message.content[:200]}...")
        
        # Check if we have a pending memory
        if result.get("pending_memory"):
            print("⏳ Memory proposed for confirmation")
            memory_details = result["pending_memory"]["details"]
            print(f"Category: {memory_details['category']}")
            print(f"Content: {memory_details['content']}")
            
            # Simulate user acceptance
            print("\n2. Testing user acceptance...")
            acceptance_message = HumanMessage(content="accept")
            
            # Continue the conversation with acceptance
            next_result = await graph.ainvoke(
                {
                    "messages": result["messages"] + [acceptance_message],
                    "pending_memory": result["pending_memory"]
                }, 
                config=config
            )
            
            print("✅ Memory acceptance processed")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n3. Testing professional conversation...")
    
    # Second conversation - professional topic
    work_message = HumanMessage(content="I just got promoted to senior developer at my company. I'll be leading a team of 5 engineers.")
    
    try:
        work_result = await graph.ainvoke(
            {"messages": [work_message]}, 
            config=config
        )
        
        print("✅ Professional conversation processed")
        if work_result.get("pending_memory"):
            memory_details = work_result["pending_memory"]["details"]
            print(f"Category: {memory_details['category']}")
            print(f"Content: {memory_details['content']}")
        
    except Exception as e:
        print(f"❌ Error in professional test: {e}")
    
    print("\n🎉 Test completed!")


if __name__ == "__main__":
    asyncio.run(test_memory_agent())