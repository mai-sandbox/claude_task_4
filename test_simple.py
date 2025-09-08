#!/usr/bin/env python3
"""Simple test to verify the enhanced memory agent code structure."""

import os
import sys

# Add the src directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported without errors."""
    try:
        from memory_agent.tools import MemoryCategory, classify_memory_category, upsert_memory, request_memory_confirmation
        from memory_agent.state import State
        from memory_agent.context import Context
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_memory_categories():
    """Test that memory categories are correctly defined."""
    try:
        from memory_agent.tools import MemoryCategory
        
        categories = [MemoryCategory.PERSONAL, MemoryCategory.PROFESSIONAL, MemoryCategory.OTHER]
        expected_values = ["personal", "professional", "other"]
        
        for cat, expected in zip(categories, expected_values):
            if cat.value != expected:
                print(f"✗ Category value mismatch: {cat.value} != {expected}")
                return False
        
        print("✓ Memory categories are correctly defined")
        return True
    except Exception as e:
        print(f"✗ Memory category test failed: {e}")
        return False

def test_state_structure():
    """Test that the State class has the required fields."""
    try:
        from memory_agent.state import State
        from langchain_core.messages import HumanMessage
        
        # Create a state instance
        state = State(messages=[HumanMessage(content="test")])
        
        # Check that it has the pending_memory field
        if not hasattr(state, 'pending_memory'):
            print("✗ State missing pending_memory field")
            return False
            
        print("✓ State structure is correct")
        return True
    except Exception as e:
        print(f"✗ State structure test failed: {e}")
        return False

def test_context_structure():
    """Test that the Context class works correctly."""
    try:
        from memory_agent.context import Context
        
        # Create a context instance
        context = Context(user_id="test_user")
        
        # Check required fields
        if context.user_id != "test_user":
            print("✗ Context user_id not set correctly")
            return False
            
        print("✓ Context structure is correct")
        return True
    except Exception as e:
        print(f"✗ Context structure test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Enhanced Memory Agent - Code Structure Tests")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_memory_categories, 
        test_state_structure,
        test_context_structure
    ]
    
    passed = 0
    for test in tests:
        print(f"\nRunning {test.__name__}...")
        if test():
            passed += 1
    
    print(f"\n\nResults: {passed}/{len(tests)} tests passed")
    
    if passed == len(tests):
        print("🎉 All tests passed! The enhanced memory agent structure is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)