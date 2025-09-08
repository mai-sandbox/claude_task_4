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
from memory_agent.tools import MemoryCategory

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def determine_message_categories(messages: list) -> list[MemoryCategory]:
    """Determine the categories relevant to recent messages."""
    recent_content = " ".join(
        m.content for m in messages[-3:] if hasattr(m, 'content') and m.content
    )
    
    # Use the same logic as memory categorization
    category = await tools.determine_memory_category(recent_content, "")
    
    # For message categorization, we might want to return multiple relevant categories
    # For now, return the determined category plus OTHER to catch general memories
    if category == MemoryCategory.PERSONAL:
        return [MemoryCategory.PERSONAL, MemoryCategory.OTHER]
    elif category == MemoryCategory.PROFESSIONAL:
        return [MemoryCategory.PROFESSIONAL, MemoryCategory.OTHER]
    else:
        return [MemoryCategory.OTHER, MemoryCategory.PERSONAL, MemoryCategory.PROFESSIONAL]


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Check if we're waiting for confirmation
    if state.awaiting_confirmation:
        last_message = state.messages[-1]
        if hasattr(last_message, 'content') and last_message.content:
            if last_message.content.lower().strip() == "accept":
                # User accepted, proceed with storing the memory
                if state.pending_memory:
                    await tools.upsert_memory(
                        content=state.pending_memory["content"],
                        context=state.pending_memory["context"],
                        category=MemoryCategory(state.pending_memory["category"]),
                        user_id=user_id,
                        store=cast(BaseStore, runtime.store),
                    )
                    msg = await llm.ainvoke([
                        {"role": "system", "content": "Confirm that the memory has been saved."},
                        {"role": "user", "content": "Memory saved successfully!"}
                    ])
                    return {
                        "messages": [msg],
                        "pending_memory": None,
                        "awaiting_confirmation": False
                    }
            else:
                # User rejected, clear pending memory
                msg = await llm.ainvoke([
                    {"role": "system", "content": "Acknowledge that the memory was rejected."},
                    {"role": "user", "content": "Memory not saved."}
                ])
                return {
                    "messages": [msg],
                    "pending_memory": None,
                    "awaiting_confirmation": False
                }

    # Determine relevant categories for memory retrieval
    relevant_categories = await determine_message_categories(state.messages)
    
    # Retrieve memories from relevant categories (if store is available)
    all_memories = []
    if runtime.store:
        for category in relevant_categories:
            try:
                memories = await cast(BaseStore, runtime.store).asearch(
                    ("memories", user_id, category.value),
                    query=str([m.content for m in state.messages[-3:]]),
                    limit=4,  # Reduce per category to keep total manageable
                )
                all_memories.extend(memories)
            except Exception as e:
                logger.warning(f"Error retrieving memories for category {category}: {e}")
        
        # Sort by relevance score and take top 10
        all_memories.sort(key=lambda x: x.score if x.score else 0, reverse=True)
        memories = all_memories[:10]
    else:
        memories = []

    # Format memories for inclusion in the prompt
    formatted = "\n".join(
        f"[{mem.key}]: {mem.value} (similarity: {mem.score})" for mem in memories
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
    msg = await llm.bind_tools([tools.request_memory_confirmation]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def request_confirmation(state: State, runtime: Runtime[Context]) -> dict:
    """Handle memory confirmation requests."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}
    
    # Process the first memory confirmation request
    tc = tool_calls[0]
    if tc["name"] == "request_memory_confirmation":
        args = tc["args"]
        content = args["content"]
        context = args["context"] 
        category = args["category"]
        
        # Determine category if it's a string
        if isinstance(category, str):
            category = MemoryCategory(category)
        
        # Store pending memory details
        pending_memory = {
            "content": content,
            "context": context,
            "category": category.value
        }
        
        # Create confirmation message
        confirmation_msg = await tools.request_memory_confirmation(content, context, category)
        
        result = {
            "role": "tool",
            "content": confirmation_msg,
            "tool_call_id": tc["id"],
        }
        
        return {
            "messages": [result],
            "pending_memory": pending_memory,
            "awaiting_confirmation": True
        }
    
    return {"messages": []}


async def store_memory(state: State, runtime: Runtime[Context]):
    # This function is kept for backwards compatibility but shouldn't be called
    # in the new workflow since we use confirmation first
    tool_calls = getattr(state.messages[-1], "tool_calls", [])

    # Concurrently execute all upsert_memory calls
    saved_memories = await asyncio.gather(
        *(
            tools.upsert_memory(
                **tc["args"],
                user_id=runtime.context.user_id,
                store=cast(BaseStore, runtime.store),
            )
            for tc in tool_calls
        )
    )

    # Format the results of memory storage operations
    # This provides confirmation to the model that the actions it took were completed
    results = [
        {
            "role": "tool",
            "content": mem,
            "tool_call_id": tc["id"],
        }
        for tc, mem in zip(tool_calls, saved_memories)
    ]
    return {"messages": results}


def route_message(state: State):
    """Determine the next step based on the presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # Check if it's a memory confirmation request
        tool_calls = msg.tool_calls
        if tool_calls and tool_calls[0]["name"] == "request_memory_confirmation":
            return "request_confirmation"
        # Otherwise, handle as normal tool call (backwards compatibility)
        return "store_memory"
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the memory extraction process
builder.add_node(call_model)
builder.add_edge("__start__", "call_model")
builder.add_node(request_confirmation)
builder.add_node(store_memory)
builder.add_conditional_edges("call_model", route_message, ["request_confirmation", "store_memory", END])
# After requesting confirmation, return control to user
builder.add_edge("request_confirmation", END)
# After storing memory (backwards compatibility), return to model
builder.add_edge("store_memory", "call_model")
graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
