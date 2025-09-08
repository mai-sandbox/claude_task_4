"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from . import tools, utils
from .context import Context
from .state import State

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model(model="claude-3-5-sonnet-20240620", model_provider="anthropic")


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Determine relevant categories for the current conversation
    relevant_categories = await tools.get_message_categories(
        state.messages, user_id=user_id
    )
    
    # Retrieve memories from relevant categories only
    all_memories = []
    for category in relevant_categories:
        memories = await cast(BaseStore, runtime.store).asearch(
            ("memories", user_id, category.value),
            query=str([m.content for m in state.messages[-3:]]),
            limit=5,  # Reduced per category to avoid overwhelming context
        )
        all_memories.extend(memories)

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
    # This helps the model understand the context and temporal relevance
    sys = system_prompt.format(user_info=formatted, time=datetime.now().isoformat())

    # Invoke the language model with the prepared prompt and tools
    # "bind_tools" gives the LLM the JSON schema for all tools in the list so it knows how
    # to use them.
    msg = await llm.bind_tools([tools.upsert_memory]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def prepare_memory_confirmation(state: State, runtime: Runtime[Context]):
    """Prepare memories for user confirmation."""
    # Extract tool calls from the last message
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"pending_memories": None}
    
    # Prepare memory details for confirmation
    pending_memories = []
    for tc in tool_calls:
        memory_info = {
            "tool_call_id": tc["id"],
            "content": tc["args"].get("content", ""),
            "context": tc["args"].get("context", ""),
            "memory_id": tc["args"].get("memory_id"),
        }
        
        # Categorize the memory
        category = await tools.categorize_memory(
            memory_info["content"],
            memory_info["context"], 
            user_id=runtime.context.user_id
        )
        memory_info["category"] = category.value
        pending_memories.append(memory_info)
    
    # Format confirmation message
    memory_summaries = []
    for i, mem in enumerate(pending_memories, 1):
        memory_summaries.append(
            f"{i}. [{mem['category'].upper()}] {mem['content']}\n   Context: {mem['context']}"
        )
    
    confirmation_text = f"""I'd like to save the following memor{'ies' if len(pending_memories) > 1 else 'y'}:

{chr(10).join(memory_summaries)}

Type 'accept' to save {'these memories' if len(pending_memories) > 1 else 'this memory'}, or anything else to reject."""
    
    # Use interrupt to ask for user confirmation
    user_response = interrupt(confirmation_text)
    
    return {
        "pending_memories": pending_memories,
        "user_confirmation": user_response
    }


async def store_memory(state: State, runtime: Runtime[Context]):
    """Store memories based on user confirmation."""
    if not state.pending_memories:
        return {"messages": []}
    
    user_response = state.user_confirmation
    
    if user_response and user_response.lower().strip() == "accept":
        # User accepted, store the memories
        saved_memories = []
        for memory_info in state.pending_memories:
            # Store using the already categorized information
            mem_id = memory_info["memory_id"] or tools.uuid.uuid4()
            
            await cast(BaseStore, runtime.store).aput(
                ("memories", runtime.context.user_id, memory_info["category"]),
                key=str(mem_id),
                value={
                    "content": memory_info["content"], 
                    "context": memory_info["context"],
                    "category": memory_info["category"]
                },
            )
            saved_memories.append(f"Stored {memory_info['category']} memory {mem_id}")
        
        # Format the results
        results = [
            {
                "role": "tool",
                "content": saved_mem,
                "tool_call_id": memory_info["tool_call_id"],
            }
            for memory_info, saved_mem in zip(state.pending_memories, saved_memories)
        ]
        
        return {
            "messages": results,
            "pending_memories": None,
            "user_confirmation": None
        }
    else:
        # User rejected, create rejection messages
        results = [
            {
                "role": "tool", 
                "content": "Memory storage rejected by user",
                "tool_call_id": memory_info["tool_call_id"],
            }
            for memory_info in state.pending_memories
        ]
        
        return {
            "messages": results,
            "pending_memories": None,
            "user_confirmation": None
        }


def route_after_model(state: State):
    """Determine the next step after model response."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # If there are tool calls, prepare for user confirmation
        return "prepare_confirmation"
    # Otherwise, finish; user can send the next message
    return END


def route_after_confirmation(state: State):
    """Route after user confirmation is prepared."""
    if state.pending_memories:
        return "store_memory"
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the enhanced memory extraction process
builder.add_node("call_model", call_model)
builder.add_edge("__start__", "call_model")

builder.add_node("prepare_confirmation", prepare_memory_confirmation)
builder.add_node("store_memory", store_memory)

# Route from model to either confirmation or end
builder.add_conditional_edges(
    "call_model", 
    route_after_model, 
    ["prepare_confirmation", END]
)

# After confirmation, always go to store_memory
builder.add_edge("prepare_confirmation", "store_memory")

# After storing memory, return to model to generate response
builder.add_edge("store_memory", "call_model")

graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
