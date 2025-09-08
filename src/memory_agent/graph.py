"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore

from memory_agent import tools, utils
from memory_agent.context import Context
from memory_agent.state import State

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model("claude-3-5-sonnet-20241022", model_provider="anthropic")


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Determine the category of recent messages for targeted memory retrieval
    recent_messages = [m.content for m in state.messages[-3:] if hasattr(m, 'content') and m.content]
    if recent_messages:
        message_category = await tools.categorize_message(recent_messages)
        
        # Retrieve memories from the determined category
        memories = await tools.get_memories_by_category(
            user_id=user_id,
            category=message_category,
            query=str(recent_messages),
            store=cast(BaseStore, runtime.store),
            limit=10
        )
        
        # Also get some memories from other categories for broader context
        other_categories = [cat for cat in ["personal", "professional", "other"] if cat != message_category]
        for other_cat in other_categories[:1]:  # Just get from one other category
            other_memories = await tools.get_memories_by_category(
                user_id=user_id,
                category=other_cat,
                query=str(recent_messages),
                store=cast(BaseStore, runtime.store),
                limit=3
            )
            memories.extend(other_memories)
    else:
        # Fallback: search all categories if no recent messages
        memories = []
        for category in ["personal", "professional", "other"]:
            cat_memories = await tools.get_memories_by_category(
                user_id=user_id,
                category=category,
                query="",
                store=cast(BaseStore, runtime.store),
                limit=3
            )
            memories.extend(cat_memories)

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
    sys = system_prompt.format(user_info=formatted, time=datetime.now().isoformat())

    # Invoke the language model with the prepared prompt and tools
    msg = await llm.bind_tools([tools.upsert_memory]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def prepare_memory_approval(state: State, runtime: Runtime[Context]) -> dict:
    """Extract memory tool calls and prepare them for user approval."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}
    
    # Store pending memories for approval
    pending_memories = []
    for tc in tool_calls:
        memory_data = tc["args"].copy()
        memory_data["tool_call_id"] = tc["id"]
        pending_memories.append(memory_data)
    
    # Format memory descriptions for user review
    memory_descriptions = []
    for i, mem in enumerate(pending_memories, 1):
        desc = f"{i}. Category: {mem.get('category', 'unknown')}\n"
        desc += f"   Content: {mem.get('content', 'N/A')}\n"
        desc += f"   Context: {mem.get('context', 'N/A')}"
        memory_descriptions.append(desc)
    
    approval_message = "I would like to save the following memories:\n\n" + "\n\n".join(memory_descriptions)
    approval_message += "\n\nDo you approve saving these memories? Please respond with 'accept' to save them or anything else to reject."
    
    # Use interrupt to pause for user approval
    interrupt(approval_message)
    
    return {"pending_memories": pending_memories}


async def handle_memory_approval(state: State, runtime: Runtime[Context]) -> dict:
    """Handle the user's approval response and save or reject memories accordingly."""
    if not state.pending_memories:
        return {"messages": []}
    
    # Get the user's latest message (should be their approval response)
    user_response = state.messages[-1].content.strip().lower() if state.messages else ""
    
    if user_response == "accept":
        # User approved - save all pending memories
        saved_memories = await asyncio.gather(
            *(
                tools.upsert_memory(
                    content=mem["content"],
                    context=mem["context"],
                    category=mem["category"],
                    memory_id=mem.get("memory_id"),
                    user_id=runtime.context.user_id,
                    store=cast(BaseStore, runtime.store),
                )
                for mem in state.pending_memories
            )
        )
        
        # Create tool result messages
        results = [
            {
                "role": "tool",
                "content": saved_mem,
                "tool_call_id": mem["tool_call_id"],
            }
            for mem, saved_mem in zip(state.pending_memories, saved_memories)
        ]
        
        confirmation_msg = {
            "role": "assistant", 
            "content": f"Great! I've successfully saved {len(saved_memories)} memories."
        }
        
        return {
            "messages": results + [confirmation_msg],
            "pending_memories": None,
            "user_approval": "accept"
        }
    else:
        # User rejected - create rejection messages
        results = [
            {
                "role": "tool",
                "content": "Memory storage was rejected by the user",
                "tool_call_id": mem["tool_call_id"],
            }
            for mem in state.pending_memories
        ]
        
        rejection_msg = {
            "role": "assistant",
            "content": "I understand. I won't save those memories."
        }
        
        return {
            "messages": results + [rejection_msg],
            "pending_memories": None,
            "user_approval": "reject"
        }


def route_after_model(state: State):
    """Route after model call based on presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        return "prepare_memory_approval"
    return END


def route_after_approval(state: State):
    """Route after memory approval preparation."""
    if state.pending_memories:
        return "handle_memory_approval"
    return END


def route_after_handling_approval(state: State):
    """Route after handling memory approval."""
    # Always return to call_model to continue the conversation
    return "call_model"


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the enhanced flow with approval workflow
builder.add_node("call_model", call_model)
builder.add_edge("__start__", "call_model")

builder.add_node("prepare_memory_approval", prepare_memory_approval)
builder.add_conditional_edges("call_model", route_after_model, ["prepare_memory_approval", END])

builder.add_node("handle_memory_approval", handle_memory_approval)
builder.add_conditional_edges("prepare_memory_approval", route_after_approval, ["handle_memory_approval", END])

# After handling approval, continue the conversation
builder.add_conditional_edges("handle_memory_approval", route_after_handling_approval, ["call_model"])

graph = builder.compile()
graph.name = "EnhancedMemoryAgent"


__all__ = ["graph"]
