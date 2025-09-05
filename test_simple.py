#!/usr/bin/env python3
"""Simple test script to check basic functionality."""

import os
from langchain_core.messages import HumanMessage

# Set test API key
os.environ["ANTHROPIC_API_KEY"] = "test-key"

from src.memory_agent.graph import graph
from src.memory_agent.context import Context


def test_basic_functionality():
    """Test basic import and graph structure."""
    print("🔍 Testing basic functionality...")
    
    # Test 1: Check if graph is properly constructed
    print(f"✅ Graph created: {graph.name}")
    print(f"✅ Graph nodes: {list(graph.get_graph().nodes.keys())}")
    
    # Test 2: Check context creation
    context = Context(user_id="test_user")
    print(f"✅ Context created: {context.user_id}")
    
    print("🎉 Basic tests passed!")


if __name__ == "__main__":
    test_basic_functionality()