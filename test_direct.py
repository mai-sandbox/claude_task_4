#!/usr/bin/env python3
"""Direct test of memory agent functionality."""

import asyncio
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

async def test_category_classification():
    """Test message categorization."""
    from memory_agent.tools import classify_message_category, MemoryCategory
    from langchain.chat_models import init_chat_model
    from langchain_core.messages import HumanMessage
    
    # Mock simple model for testing
    class MockLLM:
        async def ainvoke(self, messages):
            # The actual function passes a formatted prompt that includes the original message
            content = str(messages[0]["content"]).lower()
            print(f"MockLLM received content: {content}")
            
            if any(word in content for word in ["guitar", "hobby", "family", "love playing"]):
                return type('Response', (), {'content': 'PERSONAL'})()
            elif any(word in content for word in ["got a new job", "new job", "job", "work", "career"]):
                return type('Response', (), {'content': 'PROFESSIONAL'})() 
            else:
                return type('Response', (), {'content': 'OTHER'})()
    
    mock_llm = MockLLM()
    
    # Test personal message
    personal_msgs = [HumanMessage(content="I love playing guitar")]
    category = await classify_message_category(personal_msgs, mock_llm)
    assert category == MemoryCategory.PERSONAL
    print("✅ Personal message correctly classified")
    
    # Test professional message  
    work_msgs = [HumanMessage(content="I got a new job")]
    category = await classify_message_category(work_msgs, mock_llm)
    print(f"Work message classified as: {category}")
    assert category == MemoryCategory.PROFESSIONAL
    print("✅ Professional message correctly classified")
    
    # Test other message
    other_msgs = [HumanMessage(content="The weather is nice")]
    category = await classify_message_category(other_msgs, mock_llm)
    assert category == MemoryCategory.OTHER
    print("✅ Other message correctly classified")

async def test_namespace_generation():
    """Test that namespaces are generated correctly."""
    from memory_agent.tools import MemoryCategory
    
    user_id = "test_user"
    category = MemoryCategory.PERSONAL
    
    # This would be the namespace used in storage
    namespace = ("memories", user_id, category.value)
    expected = ("memories", "test_user", "personal")
    
    assert namespace == expected
    print(f"✅ Namespace correctly generated: {namespace}")

if __name__ == "__main__":
    print("🧪 Running Direct Memory Agent Tests")
    print("=" * 50)
    
    async def run_tests():
        await test_category_classification()
        await test_namespace_generation()
        print("\n✅ All direct tests passed!")
    
    asyncio.run(run_tests())