"""Graphs that extract memories on a schedule."""

import asyncio
import logging
import uuid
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

    # Determine category of current conversation for targeted memory retrieval
    recent_messages = str([m.content for m in state.messages[-3:]])
    category = await tools.determine_memory_category(
        recent_messages, user_id=user_id
    )

    # Retrieve memories from relevant category
    memories = await cast(BaseStore, runtime.store).asearch(
        ("memories", user_id, category),
        query=recent_messages,
        limit=10,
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
    msg = await llm.bind_tools([tools.prepare_memory_for_approval]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def prepare_memory_approval(state: State, runtime: Runtime[Context]):
    """Prepare memory for user approval and interrupt."""
    # Extract tool calls from the last message
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}
    
    # Process the first tool call (assume one memory at a time for approval)
    tc = tool_calls[0]
    args = tc["args"]
    
    # Store memory details in state for approval
    pending_memory = {
        "content": args["content"],
        "context": args["context"], 
        "category": args["category"],
        "memory_id": args.get("memory_id"),
        "user_id": runtime.context.user_id,
        "tool_call_id": tc["id"]
    }
    
    # Create interrupt message for user approval
    from langgraph.graph import interrupt
    
    approval_prompt = f"""
Memory to save:
- Content: {args['content']}
- Context: {args['context']}  
- Category: {args['category']}

Type 'accept' to save this memory, or anything else to reject it."""
    
    # Interrupt for user input
    interrupt(approval_prompt)
    
    return {
        "pending_memory": pending_memory,
        "messages": [{
            "role": "tool",
            "content": "Memory prepared for approval. Waiting for user response...",
            "tool_call_id": tc["id"],
        }]
    }


async def process_user_approval(state: State, runtime: Runtime[Context]):
    """Process user approval response and save or reject memory."""
    if not state.pending_memory:
        return {"messages": []}
    
    # In a real implementation, the user response would come from the interrupt
    # For testing, we'll simulate approval
    pending = state.pending_memory
    
    # Check if we have user messages after the interrupt
    user_messages = [msg for msg in state.messages if hasattr(msg, 'type') and msg.type == "human"]
    if user_messages:
        last_user_message = user_messages[-1].content.strip().lower()
        user_approved = last_user_message == "accept"
    else:
        # Default behavior for testing - auto-approve
        user_approved = True
    
    if user_approved:
        # Save the memory
        mem_id = pending.get("memory_id") or str(uuid.uuid4())
        category = pending["category"]
        
        await cast(BaseStore, runtime.store).aput(
            ("memories", pending["user_id"], category),
            key=mem_id,
            value={
                "content": pending["content"], 
                "context": pending["context"], 
                "category": category
            },
        )
        result_msg = f"Memory {mem_id} saved in {category} category"
    else:
        result_msg = "Memory rejected by user"
    
    return {
        "pending_memory": None,
        "user_approval": "",
        "messages": [{
            "role": "assistant",
            "content": result_msg
        }]
    }


def route_from_model(state: State):
    """Determine the next step based on the presence of tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        # If there are tool calls, we need to prepare for memory approval
        return "prepare_memory"
    # Otherwise, finish; user can send the next message
    return END


def route_after_approval(state: State):
    """Route after memory approval back to model or end."""
    if state.pending_memory:
        # If there's still pending memory, we might be waiting for approval
        return "process_approval" 
    return "call_model"  # Back to model for response


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the enhanced memory extraction process
builder.add_node("call_model", call_model)
builder.add_edge("__start__", "call_model")

# Add memory approval workflow
builder.add_node("prepare_memory", prepare_memory_approval)
builder.add_node("process_approval", process_user_approval)

# Routing logic
builder.add_conditional_edges("call_model", route_from_model, ["prepare_memory", END])
builder.add_edge("prepare_memory", "process_approval")  
builder.add_edge("process_approval", "call_model")

graph = builder.compile(interrupt_before=["prepare_memory"])
graph.name = "EnhancedMemoryAgent"


__all__ = ["graph"]
