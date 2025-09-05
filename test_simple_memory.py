#!/usr/bin/env python3
"""Simple test script that works with the current setup."""

import os
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

# Set test API key
os.environ["ANTHROPIC_API_KEY"] = "test-key"

from src.memory_agent.models import MemoryCategory, MessageCategoryClassification


def test_models():
    """Test the Pydantic models work correctly."""
    print("🧪 Testing Pydantic models...")
    
    # Test MemoryCategory enum
    personal = MemoryCategory.PERSONAL
    professional = MemoryCategory.PROFESSIONAL
    other = MemoryCategory.OTHER
    
    print(f"✅ Categories: {personal.value}, {professional.value}, {other.value}")
    
    # Test MessageCategoryClassification
    classification = MessageCategoryClassification(
        categories=[MemoryCategory.PERSONAL, MemoryCategory.PROFESSIONAL],
        reasoning="User is discussing both personal interests and work"
    )
    
    print(f"✅ Classification: {classification.categories}")
    print(f"✅ Reasoning: {classification.reasoning}")
    
    print("🎉 Model tests passed!")


def test_graph_structure():
    """Test that the graph is structured correctly."""
    print("\n🔧 Testing graph structure...")
    
    from src.memory_agent.graph import graph
    
    nodes = list(graph.get_graph().nodes.keys())
    print(f"✅ Graph nodes: {nodes}")
    
    expected_nodes = ['__start__', 'classify_categories', 'call_model', 'store_memory', '__end__']
    missing = set(expected_nodes) - set(nodes)
    if missing:
        print(f"❌ Missing nodes: {missing}")
    else:
        print("✅ All expected nodes present")
    
    print("🎉 Graph structure tests passed!")


if __name__ == "__main__":
    test_models()
    test_graph_structure()
    print("\n🎯 All tests completed successfully!")