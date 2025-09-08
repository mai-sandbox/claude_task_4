#!/usr/bin/env python3
"""Test script for the enhanced memory agent with categorization and interrupts."""

import asyncio
import sys
sys.path.append('src')

from memory_agent.tools import MemoryCategory, categorize_memory, get_message_categories


async def test_memory_categorization():
    """Test memory categorization functionality."""
    print("Testing memory categorization...")
    
    test_cases = [
        {
            "content": "User loves hiking on weekends with family",
            "context": "Mentioned during casual conversation about hobbies",
            "expected": MemoryCategory.PERSONAL
        },
        {
            "content": "User is a software engineer working on AI projects",
            "context": "Mentioned during discussion about career",
            "expected": MemoryCategory.PROFESSIONAL
        },
        {
            "content": "Paris is the capital of France",
            "context": "Random fact mentioned during geography discussion",
            "expected": MemoryCategory.OTHER
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        try:
            print(f"\nTest {i}:")
            print(f"Content: {test_case['content']}")
            print(f"Context: {test_case['context']}")
            
            category = await categorize_memory(
                test_case["content"],
                test_case["context"],
                user_id="test_user"
            )
            
            print(f"Predicted category: {category.value}")
            print(f"Expected category: {test_case['expected'].value}")
            print(f"✓ Test {i} passed" if category == test_case['expected'] else f"✗ Test {i} failed")
            
        except Exception as e:
            print(f"✗ Test {i} failed with error: {e}")


async def test_message_categorization():
    """Test message categorization functionality."""
    print("\n\nTesting message categorization...")
    
    class MockMessage:
        def __init__(self, content):
            self.content = content
    
    test_messages = [
        MockMessage("Hey, how are you? I went hiking last weekend with my family"),
        MockMessage("It was amazing! We saw beautiful views"),
        MockMessage("Do you have any hiking recommendations?")
    ]
    
    try:
        categories = await get_message_categories(test_messages, user_id="test_user")
        print(f"Message categories: {[cat.value for cat in categories]}")
        print("✓ Message categorization test passed")
    except Exception as e:
        print(f"✗ Message categorization test failed: {e}")


async def test_graph_structure():
    """Test that the graph structure is correct."""
    print("\n\nTesting graph structure...")
    
    from memory_agent.graph import graph
    
    expected_nodes = {'__start__', 'call_model', 'prepare_confirmation', 'store_memory'}
    actual_nodes = set(graph.nodes.keys())
    
    print(f"Expected nodes: {expected_nodes}")
    print(f"Actual nodes: {actual_nodes}")
    
    if expected_nodes == actual_nodes:
        print("✓ Graph structure test passed")
    else:
        print(f"✗ Graph structure test failed")
        print(f"Missing nodes: {expected_nodes - actual_nodes}")
        print(f"Extra nodes: {actual_nodes - expected_nodes}")


async def main():
    """Run all tests."""
    print("Running enhanced memory agent tests...")
    print("=" * 50)
    
    await test_memory_categorization()
    await test_message_categorization() 
    await test_graph_structure()
    
    print("\n" + "=" * 50)
    print("Tests completed!")


if __name__ == "__main__":
    asyncio.run(main())