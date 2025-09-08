#!/usr/bin/env python3
"""Test script to verify the enhanced memory agent structure."""

import sys
sys.path.append('src')

from memory_agent.tools import MemoryCategory
from memory_agent.state import State
from memory_agent.context import Context
from memory_agent.graph import graph


def test_enum_values():
    """Test that memory categories are correctly defined."""
    print("Testing MemoryCategory enum...")
    
    expected_categories = {"personal", "professional", "other"}
    actual_categories = {cat.value for cat in MemoryCategory}
    
    print(f"Expected categories: {expected_categories}")
    print(f"Actual categories: {actual_categories}")
    
    if expected_categories == actual_categories:
        print("✓ MemoryCategory enum test passed")
        return True
    else:
        print("✗ MemoryCategory enum test failed")
        return False


def test_state_structure():
    """Test that State has the required fields."""
    print("\nTesting State structure...")
    
    state = State(messages=[])
    
    required_fields = {"messages", "pending_memories", "user_confirmation"}
    actual_fields = set(state.__annotations__.keys())
    
    print(f"Required fields: {required_fields}")
    print(f"Actual fields: {actual_fields}")
    
    if required_fields.issubset(actual_fields):
        print("✓ State structure test passed")
        return True
    else:
        print("✗ State structure test failed")
        missing = required_fields - actual_fields
        print(f"Missing fields: {missing}")
        return False


def test_graph_structure():
    """Test that the graph has the correct structure."""
    print("\nTesting graph structure...")
    
    expected_nodes = {'__start__', 'call_model', 'prepare_confirmation', 'store_memory'}
    actual_nodes = set(graph.nodes.keys())
    
    print(f"Expected nodes: {expected_nodes}")
    print(f"Actual nodes: {actual_nodes}")
    print(f"Graph name: {graph.name}")
    
    if expected_nodes == actual_nodes:
        print("✓ Graph structure test passed")
        return True
    else:
        print("✗ Graph structure test failed")
        missing = expected_nodes - actual_nodes
        extra = actual_nodes - expected_nodes
        if missing:
            print(f"Missing nodes: {missing}")
        if extra:
            print(f"Extra nodes: {extra}")
        return False


def test_context_structure():
    """Test that Context has default values."""
    print("\nTesting Context structure...")
    
    context = Context()
    
    print(f"Default user_id: {context.user_id}")
    print(f"Default model: {context.model}")
    print(f"System prompt type: {type(context.system_prompt).__name__}")
    
    if (context.user_id == "default" and 
        "claude" in context.model and
        isinstance(context.system_prompt, str)):
        print("✓ Context structure test passed")
        return True
    else:
        print("✗ Context structure test failed")
        return False


def main():
    """Run all structure tests."""
    print("Running enhanced memory agent structure tests...")
    print("=" * 55)
    
    tests = [
        test_enum_values,
        test_state_structure,
        test_graph_structure, 
        test_context_structure
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n" + "=" * 55)
    passed = sum(results)
    total = len(results)
    print(f"Tests completed: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All structure tests passed!")
        return 0
    else:
        print("❌ Some tests failed")
        return 1


if __name__ == "__main__":
    exit(main())