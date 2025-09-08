"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast, List

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import interrupt, Command

from memory_agent import tools, utils
from memory_agent.context import Context
from memory_agent.state import State
from memory_agent.tools import CategoryClassification, MemoryCategory

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
# We'll initialize this inside functions where we have access to context


async def classify_message_category(state: State, runtime: Runtime[Context]) -> dict:
    """Classify the category of recent messages to determine which memories to retrieve."""
    # Initialize model with context - use the full model name directly
    model = runtime.context.model
    llm = init_chat_model(model=model)
    
    # Get recent messages for category classification
    recent_messages = state.messages[-3:] if len(state.messages) >= 3 else state.messages
    
    classification_prompt = """Analyze the recent conversation messages and classify what category they primarily relate to:
- personal: family, hobbies, health, personal relationships, personal interests, personal life events
- professional: work, career, business, professional relationships, job-related topics  
- other: general knowledge, facts, weather, news, or topics that don't clearly fit personal/professional

Consider the overall context and theme of the conversation."""

    # Use structured output for reliable category classification
    classifier = llm.with_structured_output(CategoryClassification)
    classification = await classifier.ainvoke([
        {"role": "system", "content": classification_prompt},
        *recent_messages
    ])
    
    return {"current_category": classification.category}


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt
    
    # Initialize LLM with context - use the full model name directly
    llm = init_chat_model(model=model)
    
    # Get current conversation category if available
    current_category = state.current_category
    
    # Retrieve memories based on category if classification is available
    memories = []
    if current_category:
        # Search in the specific category first
        memories = await cast(BaseStore, runtime.store).asearch(
            ("memories", user_id, current_category),
            query=str([m.content for m in state.messages[-3:]]),
            limit=7,
        )
        
        # If not enough memories found, search in other categories too
        if len(memories) < 5:
            for category in MemoryCategory:
                if category.value != current_category:
                    additional_memories = await cast(BaseStore, runtime.store).asearch(
                        ("memories", user_id, category.value),
                        query=str([m.content for m in state.messages[-3:]]),
                        limit=3,
                    )
                    memories.extend(additional_memories)
                    if len(memories) >= 10:
                        break
    else:
        # Fallback: search across all categories
        for category in MemoryCategory:
            cat_memories = await cast(BaseStore, runtime.store).asearch(
                ("memories", user_id, category.value),
                query=str([m.content for m in state.messages[-3:]]),
                limit=4,
            )
            memories.extend(cat_memories)

    # Format memories for inclusion in the prompt
    formatted = "\n".join(
        f"[{mem.key}]: {mem.value} (similarity: {mem.score})" for mem in memories[:10]
    )
    if formatted:
        formatted = f"""
<memories>
{formatted}
</memories>"""

    # Prepare the system prompt with user memories and current time
    sys = system_prompt.format(user_info=formatted, time=datetime.now().isoformat())

    # Invoke the language model with the updated propose_memory tool
    msg = await llm.bind_tools([tools.propose_memory]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages]
    )
    return {"messages": [msg]}


async def propose_memory_for_confirmation(state: State, runtime: Runtime[Context]):
    """Extract memory proposals and request user confirmation."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}
    
    # For now, handle single memory proposal (can be extended for multiple)
    tc = tool_calls[0]
    memory_details = await tools.propose_memory(
        **tc["args"],
        user_id=runtime.context.user_id,
        store=cast(BaseStore, runtime.store),
    )
    
    # Store the proposed memory details in state for later processing
    pending_memory = {
        "details": memory_details,
        "tool_call_id": tc["id"]
    }
    
    # Create user-friendly confirmation message
    category = memory_details["category"]
    content = memory_details["content"]
    context = memory_details["context"]
    
    confirmation_msg = f"""I'd like to save this {category.value} memory:

**Content:** {content}
**Context:** {context}
**Category:** {category.value}

Do you want me to save this memory? Please respond with 'accept' to save or anything else to reject."""
    
    # Use interrupt to pause execution and wait for user input
    interrupt(confirmation_msg)
    
    return {
        "pending_memory": pending_memory
    }


async def process_memory_confirmation(state: State, runtime: Runtime[Context]):
    """Process user's response to memory confirmation."""
    if not state.pending_memory:
        return {"messages": []}
    
    # Get the user's most recent message (their response to our confirmation request)
    if not state.messages:
        return {"messages": []}
        
    user_message = state.messages[-1]
    user_response = user_message.content.lower().strip() if hasattr(user_message, 'content') else ""
    
    memory_details = state.pending_memory["details"]
    tool_call_id = state.pending_memory["tool_call_id"]
    
    if user_response == "accept":
        # User approved - save the memory
        saved_memory = await tools.upsert_memory(
            content=memory_details["content"],
            context=memory_details["context"],
            category=memory_details["category"],
            memory_id=memory_details["memory_id"],
            user_id=runtime.context.user_id,
            store=cast(BaseStore, runtime.store),
        )
        
        result_message = {
            "role": "tool",
            "content": f"✅ {saved_memory}",
            "tool_call_id": tool_call_id,
        }
    else:
        # User rejected - don't save
        result_message = {
            "role": "tool", 
            "content": f"❌ Memory rejected by user. Not saved.",
            "tool_call_id": tool_call_id,
        }
    
    return {
        "messages": [result_message],
        "pending_memory": None
    }


def route_after_classification(state: State):
    """Route to model after category classification."""
    return "call_model"


def route_message(state: State):
    """Determine the next step based on the presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # If there are tool calls, we need to propose memory for confirmation
        return "propose_memory_for_confirmation"
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Add a function to check if we're resuming from an interrupt with pending memory
def route_start(state: State):
    """Route from start - check if we need to process a pending memory first."""
    if state.pending_memory:
        return "process_memory_confirmation"
    return "classify_message_category"


# Define the enhanced flow of the memory extraction process
builder.add_node("classify_message_category", classify_message_category)
builder.add_node("call_model", call_model)
builder.add_node("propose_memory_for_confirmation", propose_memory_for_confirmation)
builder.add_node("process_memory_confirmation", process_memory_confirmation)

# Start by checking if we have a pending memory to process
builder.add_conditional_edges("__start__", route_start, ["process_memory_confirmation", "classify_message_category"])
builder.add_edge("classify_message_category", "call_model")

# Route based on whether model wants to create memories
builder.add_conditional_edges("call_model", route_message, ["propose_memory_for_confirmation", END])

# After processing confirmation, return to model for response
builder.add_edge("process_memory_confirmation", "call_model")

# Compile without checkpointer - LangGraph Server handles persistence automatically
graph = builder.compile()

graph.name = "MemoryAgent"


__all__ = ["graph"]
