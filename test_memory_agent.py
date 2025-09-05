#!/usr/bin/env python3
"""Simple test script to verify memory agent functionality."""

import asyncio
import sys
sys.path.append('src')

from memory_agent.tools import classify_memory_category, classify_conversation_category


async def test_category_classification():
    """Test the category classification functions."""
    print("Testing memory category classification...")
    
    # Test personal memory
    personal_content = "User mentioned they love hiking and go every weekend"
    personal_context = "Casual conversation about hobbies"
    personal_category = await classify_memory_category(personal_content, personal_context)
    print(f"Personal memory classified as: {personal_category}")
    
    # Test professional memory  
    professional_content = "User is a software engineer working on AI projects"
    professional_context = "Discussion about career and work"
    professional_category = await classify_memory_category(professional_content, professional_context)
    print(f"Professional memory classified as: {professional_category}")
    
    # Test other memory
    other_content = "The capital of France is Paris"
    other_context = "Geography trivia question"
    other_category = await classify_memory_category(other_content, other_context)
    print(f"General knowledge classified as: {other_category}")
    

if __name__ == "__main__":
    # Only run if langchain dependencies are available
    try:
        asyncio.run(test_category_classification())
    except ImportError as e:
        print(f"Skipping test due to missing dependency: {e}")
        print("This is expected if langchain is not installed.")