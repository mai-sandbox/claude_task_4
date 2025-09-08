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

    # Classify message category to retrieve relevant memories
    message_category = await tools.classify_message_category(state.messages)
    
    # Retrieve category-specific memories or all if category is "all"
    all_memories = []
    if message_category == "all":
        # Search across all categories
        for category in ["personal", "professional", "other"]:
            try:
                category_memories = await cast(BaseStore, runtime.store).asearch(
                    ("memories", user_id, category),
                    query=str([m.content for m in state.messages[-3:]]),
                    limit=4,  # Reduced per category to keep total manageable
                )
                all_memories.extend(category_memories)
            except Exception:
                # Continue if category doesn't exist yet
                pass
    else:
        # Search only in the relevant category
        try:
            all_memories = await cast(BaseStore, runtime.store).asearch(
                ("memories", user_id, message_category),
                query=str([m.content for m in state.messages[-3:]]),
                limit=10,
            )
        except Exception:
            # If category doesn't exist yet, no memories to retrieve
            all_memories = []
    
    memories = all_memories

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
    msg = await llm.bind_tools([tools.upsert_memory]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def prepare_memory_confirmation(state: State, runtime: Runtime[Context]):
    """Prepare memories for user confirmation instead of storing immediately."""
    # Extract tool calls from the last message
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    # Store pending memories for confirmation
    pending_memories = []
    for tc in tool_calls:
        content = tc["args"]["content"]
        context = tc["args"]["context"]
        
        # Classify the memory category
        category = await tools.classify_memory_category(content, context)
        
        pending_memories.append({
            "content": content,
            "context": context,
            "category": category,
            "tool_call_id": tc["id"],
            "args": tc["args"]
        })
    
    # Format confirmation message
    if pending_memories:
        memory_descriptions = []
        for i, mem in enumerate(pending_memories, 1):
            memory_descriptions.append(
                f"{i}. [{mem['category'].upper()}] {mem['content']}"
                + (f" (Context: {mem['context']})" if mem['context'] else "")
            )
        
        confirmation_message = (
            f"I'd like to save {len(pending_memories)} memory(ies):\n\n"
            + "\n".join(memory_descriptions) +
            "\n\nType 'accept' to save these memories, or anything else to reject them."
        )
        
        return {
            "messages": [{
                "role": "assistant",
                "content": confirmation_message
            }],
            "pending_memories": pending_memories
        }
    
    return {"pending_memories": []}

async def handle_memory_confirmation(state: State, runtime: Runtime[Context]):
    """Handle user's confirmation response and store or reject memories."""
    if not state.pending_memories:
        return {"messages": []}
    
    # Get the user's last message
    last_message = state.messages[-1]
    user_response = getattr(last_message, "content", "").strip().lower()
    
    if user_response == "accept":
        # Store all pending memories
        saved_memories = await asyncio.gather(
            *(
                tools.upsert_memory(
                    **mem["args"],
                    user_id=runtime.context.user_id,
                    store=cast(BaseStore, runtime.store),
                )
                for mem in state.pending_memories
            )
        )
        
        # Format confirmation message
        memory_count = len(saved_memories)
        categories = [mem["category"] for mem in state.pending_memories]
        category_counts = {cat: categories.count(cat) for cat in set(categories)}
        category_summary = ", ".join([f"{count} {cat}" for cat, count in category_counts.items()])
        
        confirmation_msg = f"✅ Saved {memory_count} memory(ies): {category_summary}"
        
        # Create tool result messages for the original tool calls
        results = [
            {
                "role": "tool",
                "content": mem,
                "tool_call_id": state.pending_memories[i]["tool_call_id"],
            }
            for i, mem in enumerate(saved_memories)
        ]
        
        return {
            "messages": results + [{
                "role": "assistant", 
                "content": confirmation_msg
            }],
            "pending_memories": None
        }
    else:
        # Reject memories
        return {
            "messages": [{
                "role": "assistant",
                "content": "❌ Memories rejected and not saved."
            }],
            "pending_memories": None
        }


def route_message(state: State):
    """Determine the next step based on the presence of tool calls or pending memories."""
    # Check if we have pending memories awaiting confirmation
    if state.pending_memories:
        return "handle_confirmation"
    
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # If there are tool calls, prepare memories for confirmation
        return "prepare_confirmation"
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the memory extraction process
builder.add_node("call_model", call_model)
builder.add_edge("__start__", "call_model")

# Add memory confirmation nodes
builder.add_node("prepare_confirmation", prepare_memory_confirmation) 
builder.add_node("handle_confirmation", handle_memory_confirmation)

# Set up conditional routing
builder.add_conditional_edges(
    "call_model", 
    route_message, 
    ["prepare_confirmation", "handle_confirmation", END]
)

# After preparing confirmation, wait for user response
builder.add_edge("prepare_confirmation", END)

# After handling confirmation, go back to model for potential response
builder.add_edge("handle_confirmation", "call_model")

graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
