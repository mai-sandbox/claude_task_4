"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph, interrupt
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langchain_core.messages import HumanMessage

from memory_agent import tools, utils
from memory_agent.context import Context
from memory_agent.state import State

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def detect_category(state: State, runtime: Runtime[Context]) -> dict:
    """Detect the category of the current conversation."""
    try:
        category_detection = await tools.detect_memory_category(
            state.messages,
            llm=llm
        )
        return {"conversation_category": category_detection.category.value}
    except Exception as e:
        logger.warning(f"Category detection failed: {e}")
        return {"conversation_category": "other"}


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Use detected conversation category for targeted memory retrieval
    category = state.conversation_category or "other"
    
    # Retrieve category-specific memories for context
    memories = await cast(BaseStore, runtime.store).asearch(
        ("memories", user_id, category),
        query=str([m.content for m in state.messages[-3:]]),
        limit=10,
    )

    # If no category-specific memories found, fall back to general search
    if not memories:
        memories = await cast(BaseStore, runtime.store).asearch(
            ("memories", user_id),
            query=str([m.content for m in state.messages[-3:]]),
            limit=5,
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

    # Enhanced system prompt with category awareness
    enhanced_system_prompt = system_prompt + f"""

Current conversation category: {category}
You should extract memories that are relevant to this {category} context.
When creating memories, ensure they include the category: {category}.
"""

    # Prepare the system prompt with user memories and current time
    sys = enhanced_system_prompt.format(user_info=formatted, time=datetime.now().isoformat())

    # Invoke the language model with the prepared prompt and tools
    msg = await llm.bind_tools([tools.upsert_memory]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def prepare_memory_confirmation(state: State, runtime: Runtime[Context]) -> dict:
    """Prepare memory storage confirmation with user."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {}
    
    # Extract memory details for confirmation
    pending_memories = []
    for tc in tool_calls:
        memory_info = {
            "tool_call_id": tc["id"],
            "content": tc["args"]["content"],
            "context": tc["args"]["context"], 
            "category": tc["args"]["category"]
        }
        pending_memories.append(memory_info)
    
    # Create confirmation message
    memory_summaries = []
    for mem in pending_memories:
        summary = f"- {mem['category'].upper()}: {mem['content']}"
        memory_summaries.append(summary)
    
    confirmation_text = f"""I want to save the following memories:

{chr(10).join(memory_summaries)}

Type 'accept' to save these memories, or anything else to reject them."""
    
    # Use interrupt to pause execution and await user input
    interrupt(confirmation_text)
    
    return {
        "pending_memories": pending_memories
    }


async def handle_confirmation(state: State, runtime: Runtime[Context]):
    """Handle user confirmation after interrupt resumes."""
    if not state.pending_memories:
        return {}
    
    # After interrupt, the user's response will be in the latest message
    last_message = state.messages[-1] if state.messages else None
    user_response = ""
    
    if last_message and hasattr(last_message, 'content'):
        user_response = str(last_message.content).lower().strip()
    
    return {"user_confirmation": user_response}


async def store_memory(state: State, runtime: Runtime[Context]):
    """Store memories after user confirmation."""
    if not state.pending_memories:
        return {}
    
    user_response = state.user_confirmation or ""
    
    if user_response == "accept":
        # User accepted - store the memories
        saved_memories = []
        results = []
        
        for mem_info in state.pending_memories:
            try:
                saved_result = await tools.upsert_memory(
                    content=mem_info["content"],
                    context=mem_info["context"],
                    category=tools.MemoryCategory(mem_info["category"]),
                    user_id=runtime.context.user_id,
                    store=cast(BaseStore, runtime.store),
                )
                saved_memories.append(saved_result)
                results.append({
                    "role": "tool",
                    "content": saved_result,
                    "tool_call_id": mem_info["tool_call_id"],
                })
            except Exception as e:
                error_msg = f"Failed to save memory: {e}"
                results.append({
                    "role": "tool",
                    "content": error_msg,
                    "tool_call_id": mem_info["tool_call_id"],
                })
        
        return {
            "messages": results,
            "pending_memories": None,
            "user_confirmation": None
        }
    else:
        # User rejected - clear pending memories
        rejection_results = []
        for mem_info in state.pending_memories:
            rejection_results.append({
                "role": "tool",
                "content": "Memory storage rejected by user",
                "tool_call_id": mem_info["tool_call_id"],
            })
        
        return {
            "messages": rejection_results,
            "pending_memories": None,
            "user_confirmation": None
        }


def route_after_category_detection(state: State):
    """Route to call_model after category detection."""
    return "call_model"


def route_after_model_call(state: State):
    """Determine the next step based on the presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # If there are tool calls, we need user confirmation
        return "prepare_confirmation"
    # Otherwise, finish; user can send the next message
    return END


def route_after_confirmation(state: State):
    """Route to handle confirmation after interrupt."""
    return "handle_confirmation"


def route_after_handling_confirmation(state: State):
    """Route to store memory after handling confirmation."""
    return "store_memory"


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the enhanced flow with category detection and confirmation
builder.add_node("detect_category", detect_category)
builder.add_node("call_model", call_model)
builder.add_node("prepare_confirmation", prepare_memory_confirmation)
builder.add_node("handle_confirmation", handle_confirmation)
builder.add_node("store_memory", store_memory)

# Define the graph flow
builder.add_edge("__start__", "detect_category")
builder.add_conditional_edges("detect_category", route_after_category_detection, ["call_model"])
builder.add_conditional_edges("call_model", route_after_model_call, ["prepare_confirmation", END])
builder.add_conditional_edges("prepare_confirmation", route_after_confirmation, ["handle_confirmation"])
builder.add_conditional_edges("handle_confirmation", route_after_handling_confirmation, ["store_memory"])
builder.add_edge("store_memory", "call_model")

graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
