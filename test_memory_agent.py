#!/usr/bin/env python3
"""Simple test script for the memory agent functionality."""

import asyncio
from src.memory_agent.tools import MemoryCategory


def classify_memory_category_test(content: str, context: str) -> str:
    """Test version of classify memory category without langchain decorators."""
    combined_text = f"{content} {context}".lower()
    
    professional_keywords = [
        "work", "job", "career", "office", "meeting", "colleague", "boss", "project",
        "business", "client", "company", "employee", "manager", "salary", "interview",
        "professional", "workplace", "team", "deadline", "corporate", "industry"
    ]
    
    personal_keywords = [
        "family", "friend", "home", "personal", "hobby", "vacation", "relationship",
        "health", "birthday", "wedding", "children", "parents", "sibling", "pet",
        "favorite", "like", "dislike", "emotion", "feeling", "private", "love"
    ]
    
    professional_count = sum(1 for keyword in professional_keywords if keyword in combined_text)
    personal_count = sum(1 for keyword in personal_keywords if keyword in combined_text)
    
    if professional_count > personal_count:
        return MemoryCategory.PROFESSIONAL.value
    elif personal_count > professional_count:
        return MemoryCategory.PERSONAL.value
    else:
        return MemoryCategory.OTHER.value


async def test_memory_classification():
    """Test memory classification functionality."""
    print("Testing memory classification...")
    
    # Test personal memory
    personal_result = classify_memory_category_test(
        "I love spending time with my family on weekends",
        "User mentioned this when discussing their hobbies"
    )
    print(f"Personal classification: {personal_result}")
    assert personal_result == MemoryCategory.PERSONAL.value
    
    # Test professional memory
    professional_result = classify_memory_category_test(
        "I have a meeting with my manager tomorrow about the project deadline", 
        "User mentioned this during work discussion"
    )
    print(f"Professional classification: {professional_result}")
    assert professional_result == MemoryCategory.PROFESSIONAL.value
    
    # Test other memory
    other_result = classify_memory_category_test(
        "The weather is nice today",
        "Random comment about weather"
    )
    print(f"Other classification: {other_result}")
    assert other_result == MemoryCategory.OTHER.value
    
    print("All classification tests passed!")


if __name__ == "__main__":
    asyncio.run(test_memory_classification())