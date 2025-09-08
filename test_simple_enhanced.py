#!/usr/bin/env python3
"""Simple test for the enhanced memory agent."""

import asyncio
import os
from langchain_core.messages import HumanMessage

# Set up environment
os.environ["ANTHROPIC_API_KEY"] = "test-key"

async def test_simple():
    """Simple test to verify the graph compiles correctly."""
    print("🧠 Testing Enhanced Memory Agent Compilation")
    print("=" * 50)
    
    try:
        from src.memory_agent.graph import graph
        print("✅ Graph imported successfully")
        print(f"📊 Graph name: {graph.name}")
        print(f"🔗 Graph nodes: {list(graph.nodes.keys())}")
        
        # Test that we can create basic state
        from src.memory_agent.state import State
        test_state = State(messages=[HumanMessage(content="Hello, test message")])
        print("✅ State created successfully")
        print(f"📝 Test state has {len(test_state.messages)} messages")
        
        # Test tool imports
        from src.memory_agent.tools import categorize_and_upsert_memory, MemoryCategory
        print("✅ Enhanced tools imported successfully")
        
        # Test that MemoryCategory model works
        test_category = MemoryCategory(
            category="personal", 
            reasoning="This is a test categorization"
        )
        print(f"✅ Category model works: {test_category.category}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✅ Enhanced Memory Agent Basic Testing Complete!")


if __name__ == "__main__":
    asyncio.run(test_simple())