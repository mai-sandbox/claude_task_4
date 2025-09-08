"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from . import tools, utils
from .context import Context
from .state import State

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Check if we're awaiting confirmation and handle user response
    if state.awaiting_confirmation and state.pending_memory:
        latest_message = state.messages[-1].content.lower().strip()
        if latest_message == "accept":
            # User accepted, save the memory
            pending = state.pending_memory
            await tools.upsert_memory(
                content=pending["content"],
                context=pending["context"],
                category=pending["category"],
                user_id=user_id,
                store=cast(BaseStore, runtime.store),
            )
            return {
                "messages": [{"role": "assistant", "content": f"Memory saved successfully in {pending['category']} category!"}],
                "pending_memory": None,
                "awaiting_confirmation": False
            }
        else:
            # User rejected, discard the memory
            return {
                "messages": [{"role": "assistant", "content": "Memory discarded as requested."}],
                "pending_memory": None,
                "awaiting_confirmation": False
            }

    # Determine category for memory retrieval based on recent messages
    recent_content = " ".join([m.content for m in state.messages[-3:] if hasattr(m, 'content')])
    detected_category = await tools.classify_memory_category(recent_content, "")

    # Retrieve the most recent memories for context with category awareness
    memories = await tools.get_memories_by_category(
        query=recent_content,
        category=detected_category,
        limit=10,
        user_id=user_id,
        store=cast(BaseStore, runtime.store),
    )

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


async def handle_confirmation_request(state: State, runtime: Runtime[Context]):
    """Handle memory confirmation requests."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    results = []
    pending_memory = None
    awaiting_confirmation = False
    
    for tc in tool_calls:
        if tc["name"] == "request_memory_confirmation":
            # Extract memory details and set up confirmation state
            args = tc["args"]
            content = args["content"]
            context = args["context"] 
            category = args["category"]
            
            pending_memory = {
                "content": content,
                "context": context,
                "category": category
            }
            awaiting_confirmation = True
            
            confirmation_message = await tools.request_memory_confirmation(
                content=content,
                context=context,
                category=category
            )
            
            results.append({
                "role": "tool",
                "content": confirmation_message,
                "tool_call_id": tc["id"],
            })
    
    return {
        "messages": results,
        "pending_memory": pending_memory,
        "awaiting_confirmation": awaiting_confirmation
    }


def route_message(state: State):
    """Determine the next step based on the presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # Check if it's a confirmation request
        tool_calls = getattr(msg, "tool_calls", [])
        if any(tc["name"] == "request_memory_confirmation" for tc in tool_calls):
            return "handle_confirmation"
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the memory extraction process
builder.add_node(call_model)
builder.add_edge("__start__", "call_model")
builder.add_node("handle_confirmation", handle_confirmation_request)
builder.add_conditional_edges("call_model", route_message, ["handle_confirmation", END])
# After handling confirmation, return control to user to get their response
builder.add_edge("handle_confirmation", END)
graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
