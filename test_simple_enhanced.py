#!/usr/bin/env python3
"""Simple test for enhanced memory agent using direct imports."""

import asyncio
import sys
from pathlib import Path

# Add the src directory to the Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from memory_agent.tools import classify_memory_category, MemoryCategory
from langgraph.store.memory import InMemoryStore


async def test_memory_classification():
    """Test the memory classification functionality."""
    print("🧠 Testing Memory Classification")
    print("=" * 40)
    
    store = InMemoryStore()
    user_id = "test_user"
    
    # Test cases
    test_cases = [
        {
            "content": "My wife Sarah loves cooking Italian food",
            "context": "Mentioned during conversation about family",
            "expected": "personal"
        },
        {
            "content": "I work as a software engineer at TechCorp",
            "context": "Discussion about career",
            "expected": "professional"
        },
        {
            "content": "I like the color blue",
            "context": "Random preference",
            "expected": "other"
        },
        {
            "content": "My boss gave me a promotion last week",
            "context": "Career update",
            "expected": "professional"
        },
        {
            "content": "My daughter is starting kindergarten",
            "context": "Family milestone",
            "expected": "personal"
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}: {test_case['content'][:50]}...")
        
        category = await classify_memory_category(
            content=test_case["content"],
            context=test_case["context"],
            user_id=user_id,
            store=store
        )
        
        status = "✅ PASS" if category == test_case["expected"] else "❌ FAIL"
        print(f"   Expected: {test_case['expected']}")
        print(f"   Got: {category}")
        print(f"   Status: {status}")
    
    print(f"\n🎉 Classification tests completed!")
    
    # Test enum values
    print(f"\n📚 Available categories:")
    for cat in MemoryCategory:
        print(f"   - {cat.value}")


if __name__ == "__main__":
    asyncio.run(test_memory_classification())