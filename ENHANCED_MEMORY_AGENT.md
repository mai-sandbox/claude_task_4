# Enhanced Memory Agent with Categorization

This enhanced memory agent now supports categorized memory storage with user approval workflows. The agent intelligently classifies memories into categories and requires human approval before saving any memories.

## 🚀 Key Features

### 1. **Categorized Memory Storage**
- **Personal**: Personal life, hobbies, family, relationships, health, personal preferences
- **Professional**: Work, career, business, education, skills, professional relationships  
- **Other**: General knowledge, facts, or anything that doesn't fit personal/professional

### 2. **Intelligent Category Classification**
- Automatically determines relevant memory categories for the current conversation
- Uses structured LLM output to classify message intent
- Retrieves only relevant memories based on conversation context

### 3. **Human-in-the-Loop Memory Approval**
- Every memory save requires explicit user approval
- Users must type "accept" to save a memory
- Any other input rejects the memory
- Uses LangGraph's interrupt system for seamless user interaction

### 4. **Enhanced Memory Retrieval**
- Memories are stored and retrieved by user_id + category
- Only retrieves memories from relevant categories
- Improves context relevance and reduces noise

## 📁 Project Structure

```
src/memory_agent/
├── __init__.py
├── context.py          # Runtime context configuration
├── graph.py            # Main graph implementation with categorization
├── models.py           # Pydantic models for categorization (NEW)
├── prompts.py          # System prompts with categorization instructions
├── state.py            # Graph state with category tracking
├── tools.py            # Enhanced upsert_memory tool with approval
└── utils.py            # Utility functions
```

## 🔧 How It Works

### Memory Saving Flow

1. **Message Classification**: New messages are analyzed to determine relevant memory categories
2. **Memory Extraction**: LLM extracts memories and automatically categorizes them
3. **User Approval**: System interrupts and asks user to approve each memory
4. **Storage**: Only approved memories are saved under user_id + category

### Memory Retrieval Flow  

1. **Category Detection**: Incoming messages are classified for relevant memory categories
2. **Targeted Retrieval**: Only memories from relevant categories are retrieved
3. **Context Formation**: Retrieved memories provide focused context for responses

## 🛠️ Technical Implementation

### New Models (`models.py`)

```python
class MemoryCategory(str, Enum):
    PERSONAL = "personal"
    PROFESSIONAL = "professional" 
    OTHER = "other"

class MessageCategoryClassification(BaseModel):
    categories: List[MemoryCategory]
    reasoning: str
```

### Enhanced Graph Flow

```
START → classify_categories → call_model → store_memory → END
                    ↓              ↓
                call_model    [interrupt for approval]
```

### Memory Storage Structure

**Before**: `("memories", user_id)`  
**After**: `("memories", user_id, category)`

This allows for category-specific memory retrieval and better organization.

## 🎯 Usage Examples

### Running the Agent

```bash
# Start the LangGraph development server
langgraph dev

# The agent will be available at:
# - API: http://127.0.0.1:2024
# - Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

### Memory Approval Workflow

When the agent wants to save a memory:

```
💬 Memory approval requested: {
  "action": "save_memory",
  "memory": {
    "content": "User loves playing guitar and learning jazz",
    "context": "Mentioned while discussing hobbies",
    "category": "personal"
  },
  "message": "Do you want to save this personal memory? Type 'accept' to save or anything else to reject."
}

User input: "accept" → ✅ Memory saved
User input: "no" → ❌ Memory rejected
```

### Category-Based Retrieval

**Personal conversation**: "Tell me about my hobbies"
- Retrieves only `personal` memories
- Focuses on hobbies, interests, personal life

**Professional conversation**: "What's my work situation?"
- Retrieves only `professional` memories  
- Focuses on career, skills, work projects

**Mixed conversation**: "Should I start a music app business?"
- Retrieves both `personal` (music interests) and `professional` (business skills) memories
- Provides comprehensive context

## 🧪 Testing

Run the test suite:

```bash
# Test basic functionality
python test_simple.py

# Test models and graph structure  
python test_simple_memory.py
```

## 📋 Configuration

The agent uses these key configuration files:

- `langgraph.json`: Defines the graph and deployment settings
- `.env`: Contains API keys and environment variables
- `src/memory_agent/context.py`: Runtime context configuration

## 🔐 Security & Privacy

- **User Control**: All memory saves require explicit user approval
- **Category Isolation**: Memories are isolated by category, preventing cross-contamination
- **Rejection Logging**: Rejected memories are not stored, respecting user privacy
- **Context Limiting**: Only relevant memories are retrieved, minimizing data exposure

## 🚧 Future Enhancements

Potential improvements for the memory system:

1. **Custom Categories**: Allow users to define their own memory categories
2. **Memory Editing**: Enable users to edit memories after they're saved  
3. **Bulk Approval**: Allow users to approve/reject multiple memories at once
4. **Memory Search**: Add semantic search across all categories
5. **Memory Expiry**: Implement TTL for memories that become stale
6. **Memory Analytics**: Provide insights into memory usage patterns

## 🐛 Known Issues & Limitations

1. **API Key Requirements**: Requires valid Anthropic API key for testing
2. **In-Memory Storage**: Default uses in-memory storage (not persistent across restarts)
3. **Single User**: Current implementation assumes single-user scenarios
4. **Category Overlap**: Some memories might legitimately belong to multiple categories

## 📚 Dependencies

Key dependencies added/modified:

- `pydantic`: For structured data models
- `langgraph`: Core framework with interrupt support
- `langchain-anthropic`: LLM provider (configurable)

## 🎉 Summary

The enhanced memory agent provides:

✅ **Categorized Memory Storage** (personal, professional, other)  
✅ **Human-in-the-Loop Approval** (type "accept" to save)  
✅ **Intelligent Category Detection** (retrieves only relevant memories)  
✅ **Enhanced Memory Structure** (user_id + category organization)  
✅ **Interrupt-Based Workflow** (seamless user interaction)  
✅ **Backwards Compatibility** (works with existing LangGraph platform)

The agent now provides much more relevant and organized memory management while giving users full control over what gets stored in their memory system.