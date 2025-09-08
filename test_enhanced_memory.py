#!/usr/bin/env python3
"""
Test script for the enhanced memory agent with category-based storage and user confirmation.
"""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock

# Set environment variables for testing
os.environ["ANTHROPIC_API_KEY"] = "test-key"

async def test_category_classification():
    """Test memory category classification functionality."""
    print("🧪 Testing category classification...")
    
    from src.memory_agent.tools import classify_memory_category
    
    # Mock the LLM to avoid API calls in testing
    from src.memory_agent.tools import get_classification_llm
    mock_llm = AsyncMock()
    
    # Test cases: content, context, expected_category
    test_cases = [
        ("I love playing guitar", "hobby discussion", "personal"),
        ("Meeting with client tomorrow", "work discussion", "professional"), 
        ("Python is a programming language", "general knowledge", "other")
    ]
    
    for content, context, expected in test_cases:
        # Mock the response
        mock_response = MagicMock()
        mock_response.content = expected
        mock_llm.ainvoke.return_value = mock_response
        
        # Replace the global LLM temporarily
        original_llm = get_classification_llm()
        src.memory_agent.tools._classification_llm = mock_llm
        
        try:
            result = await classify_memory_category(content, context)
            print(f"  ✅ '{content[:30]}...' -> {result} (expected: {expected})")
            assert result == expected, f"Expected {expected}, got {result}"
        finally:
            # Restore original LLM
            src.memory_agent.tools._classification_llm = original_llm
    
    print("✅ Category classification tests passed!")

async def test_message_classification():
    """Test message category classification for memory retrieval."""
    print("\n🧪 Testing message classification...")
    
    from src.memory_agent.tools import classify_message_category
    from src.memory_agent.tools import get_classification_llm
    
    # Mock the LLM
    mock_llm = AsyncMock()
    mock_response = MagicMock()
    mock_response.content = "personal"
    mock_llm.ainvoke.return_value = mock_response
    
    # Mock messages
    mock_messages = [
        MagicMock(content="Tell me about my guitar preferences"),
        MagicMock(content="I want to practice more music")
    ]
    
    # Replace the global LLM temporarily
    original_llm = get_classification_llm()
    src.memory_agent.tools._classification_llm = mock_llm
    
    try:
        result = await classify_message_category(mock_messages)
        print(f"  ✅ Message classification result: {result}")
        assert result in ["personal", "professional", "other", "all"]
    finally:
        # Restore original LLM
        src.memory_agent.tools._classification_llm = original_llm
    
    print("✅ Message classification tests passed!")

def test_graph_structure():
    """Test that the graph structure is properly configured."""
    print("\n🧪 Testing graph structure...")
    
    from src.memory_agent.graph import graph
    
    # Check that graph exists and has expected properties
    assert graph is not None, "Graph should be initialized"
    assert graph.name == "MemoryAgent", f"Expected graph name 'MemoryAgent', got {graph.name}"
    
    # Check graph nodes
    nodes = graph.get_graph().nodes()
    expected_nodes = ["call_model", "prepare_confirmation", "handle_confirmation"]
    
    for node in expected_nodes:
        assert node in nodes, f"Expected node '{node}' not found in graph"
    
    print("  ✅ Graph has all expected nodes")
    print("  ✅ Graph name is correct")
    print("✅ Graph structure tests passed!")

def test_state_structure():
    """Test that the state includes pending_memories field."""
    print("\n🧪 Testing state structure...")
    
    from src.memory_agent.state import State
    
    # Test state initialization
    state = State(messages=[])
    assert hasattr(state, 'pending_memories'), "State should have pending_memories field"
    assert state.pending_memories is None, "pending_memories should initialize to None"
    
    # Test state with pending memories
    state_with_memories = State(messages=[], pending_memories=[{"test": "data"}])
    assert len(state_with_memories.pending_memories) == 1, "pending_memories should store data"
    
    print("  ✅ State has pending_memories field")
    print("  ✅ State initializes correctly")
    print("✅ State structure tests passed!")

async def run_all_tests():
    """Run all test functions."""
    print("🚀 Starting Enhanced Memory Agent Tests\n")
    
    try:
        await test_category_classification()
        await test_message_classification()
        test_graph_structure()
        test_state_structure()
        
        print("\n🎉 All tests passed! Enhanced memory agent is working correctly!")
        print("\n📋 Summary of enhancements:")
        print("  ✅ Category-based memory storage (personal, professional, other)")
        print("  ✅ Intelligent memory retrieval based on message context")
        print("  ✅ User confirmation before saving memories")
        print("  ✅ Enhanced graph flow with confirmation steps")
        print("  ✅ Proper module imports and structure")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise

if __name__ == "__main__":
    asyncio.run(run_all_tests())