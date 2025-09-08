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
from .tools import classify_message_category

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Classify the message category to retrieve relevant memories
    predicted_category = await classify_message_category(state.messages, llm)
    
    # Try to retrieve memories from the predicted category first
    memories = await cast(BaseStore, runtime.store).asearch(
        ("memories", user_id, predicted_category.value),
        query=str([m.content for m in state.messages[-3:]]),
        limit=10,
    )
    
    # If no memories found in predicted category, try other categories  
    if not memories:
        for category in ["personal", "professional", "other"]:
            if category != predicted_category.value:
                memories = await cast(BaseStore, runtime.store).asearch(
                    ("memories", user_id, category),
                    query=str([m.content for m in state.messages[-3:]]),
                    limit=5,
                )
                if memories:
                    break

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


async def request_confirmation(state: State, runtime: Runtime[Context]):
    """Request user confirmation before saving memories."""
    # Extract tool calls from the last message
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}
    
    # Store pending memories for later confirmation
    pending_memories = []
    for tc in tool_calls:
        pending_memories.append({
            "tool_call_id": tc["id"],
            "args": tc["args"]
        })
    
    # Create confirmation message
    confirmation_msg = {
        "role": "assistant",
        "content": f"I'd like to save {len(pending_memories)} memory(ies). Type 'accept' to confirm, or anything else to reject."
    }
    
    return {
        "messages": [confirmation_msg],
        "pending_memories": pending_memories,
        "awaiting_confirmation": True
    }


async def process_confirmation(state: State, runtime: Runtime[Context]):
    """Process user's confirmation response."""
    if not state.awaiting_confirmation or not state.pending_memories:
        return {"awaiting_confirmation": False, "pending_memories": []}
    
    # Get the user's last message
    user_response = state.messages[-1].content.strip().lower()
    
    if user_response == "accept":
        # Save the memories
        saved_memories = await asyncio.gather(
            *(
                tools.upsert_memory(
                    **memory["args"],
                    user_id=runtime.context.user_id,
                    store=cast(BaseStore, runtime.store),
                )
                for memory in state.pending_memories
            )
        )
        
        # Format the results
        results = [
            {
                "role": "tool", 
                "content": mem,
                "tool_call_id": memory["tool_call_id"],
            }
            for memory, mem in zip(state.pending_memories, saved_memories)
        ]
        
        success_msg = {
            "role": "assistant",
            "content": f"✓ Successfully saved {len(saved_memories)} memory(ies)!"
        }
        
        return {
            "messages": results + [success_msg],
            "awaiting_confirmation": False,
            "pending_memories": []
        }
    else:
        # Reject the memories
        rejection_msg = {
            "role": "assistant", 
            "content": "Memory save rejected. No memories were stored."
        }
        
        return {
            "messages": [rejection_msg],
            "awaiting_confirmation": False,
            "pending_memories": []
        }


def route_message(state: State):
    """Determine the next step based on the state."""
    # If we're awaiting confirmation, process the user's response
    if state.awaiting_confirmation:
        return "process_confirmation"
    
    # Check if there are tool calls to process
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # If there are tool calls, request confirmation first
        return "request_confirmation"
    
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the memory extraction process
builder.add_node(call_model)
builder.add_edge("__start__", "call_model")

# Add confirmation nodes
builder.add_node(request_confirmation)
builder.add_node(process_confirmation)

# Define the routing logic
builder.add_conditional_edges("call_model", route_message, ["request_confirmation", END])
builder.add_edge("request_confirmation", END)  # Return control to user for confirmation
builder.add_edge("process_confirmation", "call_model")  # After confirmation, generate response

graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
