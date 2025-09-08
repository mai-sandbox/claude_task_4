#!/usr/bin/env python3
"""Simple test for enhanced memory agent functionality."""

import asyncio
import os
from memory_agent.tools import MemoryCategory, determine_memory_category

async def test_category_determination():
    """Test just the category determination logic."""
    print("Testing category determination...")
    
    test_cases = [
        ("I have a meeting with my boss tomorrow about the new project.", "Work discussion", MemoryCategory.PROFESSIONAL),
        ("My family is planning a vacation to the beach next summer.", "Family discussion", MemoryCategory.PERSONAL),
        ("The weather is nice today.", "General observation", MemoryCategory.OTHER),
        ("Got promoted to senior engineer at work!", "Career milestone", MemoryCategory.PROFESSIONAL),
        ("My dog learned a new trick today!", "Pet update", MemoryCategory.PERSONAL),
        ("I need to prepare for the client presentation.", "Work task", MemoryCategory.PROFESSIONAL),
        ("Planning birthday party for my daughter.", "Family event", MemoryCategory.PERSONAL),
    ]
    
    for content, context, expected in test_cases:
        result = await determine_memory_category(content, context)
        status = "✓" if result == expected else "✗"
        print(f"{status} '{content[:50]}...' -> {result} (expected: {expected})")
    
    print("\nCategory determination tests completed!")

if __name__ == "__main__":
    asyncio.run(test_category_determination())