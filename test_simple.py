#!/usr/bin/env python3
"""Simple test for memory agent categorization functionality."""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all imports work correctly."""
    try:
        from memory_agent.tools import MemoryCategory, upsert_memory, classify_message_category
        from memory_agent.state import State
        from memory_agent.graph import graph
        from memory_agent.context import Context
        
        print("✅ All imports successful!")
        
        # Test enum values
        print(f"✅ Categories available: {[c.value for c in MemoryCategory]}")
        
        # Test state initialization
        from langchain_core.messages import HumanMessage
        state = State(messages=[HumanMessage(content="test")])
        print(f"✅ State initialization successful with {len(state.messages)} message(s)")
        print(f"✅ State defaults: awaiting_confirmation={state.awaiting_confirmation}, pending_memories={state.pending_memories}")
        
        # Test context initialization
        context = Context(user_id="test_user")
        print(f"✅ Context initialized for user: {context.user_id}")
        
        return True
        
    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False

def test_categorization_logic():
    """Test the categorization enum and logic."""
    from memory_agent.tools import MemoryCategory
    
    # Test enum functionality
    assert MemoryCategory.PERSONAL.value == "personal"
    assert MemoryCategory.PROFESSIONAL.value == "professional" 
    assert MemoryCategory.OTHER.value == "other"
    
    print("✅ Category enum tests passed!")

if __name__ == "__main__":
    print("🧪 Running Simple Memory Agent Tests")
    print("=" * 50)
    
    success = test_imports()
    if success:
        test_categorization_logic()
        print("\n✅ All simple tests passed!")
    else:
        print("\n❌ Tests failed!")
        sys.exit(1)