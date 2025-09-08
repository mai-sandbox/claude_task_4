"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from memory_agent import tools, utils
from memory_agent.context import Context
from memory_agent.state import State

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Determine message category for relevant memory retrieval
    recent_messages = [m.content for m in state.messages[-3:] if hasattr(m, 'content')]
    message_text = " ".join(recent_messages).lower()
    
    # Simple category detection for retrieval
    professional_keywords = ['work', 'job', 'business', 'meeting', 'project', 'client', 'office']
    personal_keywords = ['family', 'friend', 'hobby', 'home', 'vacation', 'health']
    
    professional_score = sum(1 for keyword in professional_keywords if keyword in message_text)
    personal_score = sum(1 for keyword in personal_keywords if keyword in message_text)
    
    # Determine which categories to search
    categories_to_search = ["other"]  # Always include 'other'
    if professional_score > 0:
        categories_to_search.append("professional")
    if personal_score > 0:
        categories_to_search.append("personal")
    
    # Retrieve memories from relevant categories
    all_memories = []
    for category in categories_to_search:
        try:
            memories = await cast(BaseStore, runtime.store).asearch(
                ("memories", user_id, category),
                query=str(recent_messages),
                limit=5,
            )
            all_memories.extend(memories)
        except Exception:
            # Fallback for backwards compatibility - try old format
            if category == "other":
                try:
                    memories = await cast(BaseStore, runtime.store).asearch(
                        ("memories", user_id),
                        query=str(recent_messages),
                        limit=10,
                    )
                    all_memories.extend(memories)
                except Exception:
                    pass

    # Format memories for inclusion in the prompt
    formatted = "\n".join(
        f"[{mem.key}]: {mem.value} (similarity: {mem.score})" for mem in all_memories
    )
    if formatted:
        formatted = f"""
<memories>
{formatted}
</memories>"""

    # Prepare the system prompt with user memories and current time
    sys = system_prompt.format(user_info=formatted, time=datetime.now().isoformat())

    # Invoke the language model with enhanced tools
    msg = await llm.bind_tools([tools.upsert_memory, tools.classify_memory_category, tools.retrieve_memories_by_category]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def prepare_memory_for_confirmation(state: State, runtime: Runtime[Context]) -> dict:
    """Prepare memory for user confirmation before saving."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    # Filter for upsert_memory calls only
    memory_calls = [tc for tc in tool_calls if tc["name"] == "upsert_memory"]
    
    if not memory_calls:
        # No memory calls, execute other tools directly
        return await execute_non_memory_tools(state, runtime)
    
    # Classify memories and prepare for confirmation
    pending_memories = []
    for tc in memory_calls:
        args = tc["args"]
        content = args.get("content", "")
        context = args.get("context", "")
        
        # Classify memory category
        category = await tools.classify_memory_category(
            content=content,
            context=context,
            user_id=runtime.context.user_id,
            store=cast(BaseStore, runtime.store),
        )
        
        # Add category to args
        args["category"] = category
        pending_memories.append({
            "tool_call": tc,
            "args": args,
            "category": category
        })
    
    if pending_memories:
        # Create confirmation message
        memory_summaries = []
        for mem in pending_memories:
            memory_summaries.append(
                f"• {mem['category'].title()}: {mem['args']['content']}"
            )
        
        confirmation_msg = {
            "role": "assistant",
            "content": f"I'd like to save the following memories:\n\n" + 
                      "\n".join(memory_summaries) + 
                      "\n\nType 'accept' to save these memories, or anything else to cancel."
        }
        
        return {
            "messages": [confirmation_msg],
            "pending_memories": pending_memories,
            "awaiting_memory_confirmation": True
        }
    
    return {"messages": []}


async def execute_non_memory_tools(state: State, runtime: Runtime[Context]) -> dict:
    """Execute non-memory tool calls."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    non_memory_calls = [tc for tc in tool_calls if tc["name"] != "upsert_memory"]
    
    if not non_memory_calls:
        return {"messages": []}
    
    results = []
    for tc in non_memory_calls:
        if tc["name"] == "classify_memory_category":
            result = await tools.classify_memory_category(
                **tc["args"],
                user_id=runtime.context.user_id,
                store=cast(BaseStore, runtime.store),
            )
        elif tc["name"] == "retrieve_memories_by_category":
            result = await tools.retrieve_memories_by_category(
                **tc["args"],
                user_id=runtime.context.user_id,
                store=cast(BaseStore, runtime.store),
            )
        else:
            result = f"Unknown tool: {tc['name']}"
        
        results.append({
            "role": "tool",
            "content": result,
            "tool_call_id": tc["id"],
        })
    
    return {"messages": results}


async def handle_memory_confirmation(state: State, runtime: Runtime[Context]) -> dict:
    """Handle user confirmation for memory saving."""
    if not state.awaiting_memory_confirmation or not state.pending_memories:
        return {"messages": []}
    
    # Get the last user message
    last_message = state.messages[-1]
    user_response = getattr(last_message, "content", "").lower().strip()
    
    if user_response == "accept":
        # User confirmed, save memories
        saved_memories = []
        for mem_data in state.pending_memories:
            try:
                result = await tools.upsert_memory(
                    **mem_data["args"],
                    user_id=runtime.context.user_id,
                    store=cast(BaseStore, runtime.store),
                )
                saved_memories.append(result)
            except Exception as e:
                saved_memories.append(f"Error saving memory: {str(e)}")
        
        confirmation_msg = {
            "role": "assistant",
            "content": f"Great! I've saved {len(saved_memories)} memories:\n" + 
                      "\n".join(f"• {mem}" for mem in saved_memories)
        }
        
        return {
            "messages": [confirmation_msg],
            "pending_memories": None,
            "awaiting_memory_confirmation": False
        }
    else:
        # User cancelled
        cancel_msg = {
            "role": "assistant", 
            "content": "Understood. I won't save those memories."
        }
        
        return {
            "messages": [cancel_msg],
            "pending_memories": None,
            "awaiting_memory_confirmation": False
        }


async def store_memory(state: State, runtime: Runtime[Context]):
    """Legacy function maintained for backwards compatibility."""
    return await prepare_memory_for_confirmation(state, runtime)


def route_message(state: State):
    """Determine the next step based on the state and message type."""
    # Check if we're awaiting memory confirmation
    if state.awaiting_memory_confirmation:
        return "handle_memory_confirmation"
    
    msg = state.messages[-1]
    
    # Check if this is a user message while waiting for confirmation
    if (hasattr(msg, "type") and msg.type == "human" and 
        state.pending_memories is not None):
        return "handle_memory_confirmation"
    
    # Check for tool calls in the last message
    if getattr(msg, "tool_calls", None):
        return "store_memory"
    
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the memory extraction process
builder.add_node(call_model)
builder.add_edge("__start__", "call_model")

# Add memory processing nodes
builder.add_node(store_memory)
builder.add_node(handle_memory_confirmation)

# Set up conditional routing
builder.add_conditional_edges(
    "call_model", 
    route_message, 
    ["store_memory", "handle_memory_confirmation", END]
)

# After preparing memory for confirmation, return control to user
builder.add_edge("store_memory", END)

# After handling confirmation, return to the model for response
builder.add_edge("handle_memory_confirmation", "call_model")

graph = builder.compile()
graph.name = "EnhancedMemoryAgent"


__all__ = ["graph"]
