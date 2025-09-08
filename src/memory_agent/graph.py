"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.constants import START
from langgraph.types import interrupt

from memory_agent import tools, utils
from memory_agent.context import Context
from memory_agent.state import State
from memory_agent.tools import MemoryCategory

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and categorize memories intelligently."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Determine message categories for intelligent memory retrieval
    message_content = " ".join([m.content for m in state.messages[-3:] if hasattr(m, 'content')])
    
    # Use structured output to categorize the conversation context
    categorizer = llm.with_structured_output(MemoryCategory)
    try:
        category_result = await categorizer.ainvoke([
            {"role": "system", "content": "Analyze the conversation context and determine which memory categories are most relevant: personal (relationships, hobbies, health, family), professional (work, career, business), or other (general knowledge, preferences)."},
            {"role": "user", "content": f"Conversation context: {message_content}"}
        ])
        relevant_categories = [category_result.category]
        # Add 'other' as a fallback category
        if category_result.category != "other":
            relevant_categories.append("other")
    except:
        # Fallback to all categories if categorization fails
        relevant_categories = ["personal", "professional", "other"]

    # Retrieve memories from relevant categories
    all_memories = []
    for category in relevant_categories:
        try:
            memories = await cast(BaseStore, runtime.store).asearch(
                ("memories", user_id, category),
                query=message_content,
                limit=5,
            )
            all_memories.extend(memories)
        except:
            # Fallback to old storage format if new format doesn't exist
            memories = await cast(BaseStore, runtime.store).asearch(
                ("memories", user_id),
                query=message_content,
                limit=10,
            )
            all_memories.extend(memories)
            break

    # Sort by relevance and limit
    all_memories.sort(key=lambda x: getattr(x, 'score', 0), reverse=True)
    all_memories = all_memories[:10]

    # Format memories for inclusion in the prompt
    formatted = "\n".join(
        f"[{mem.key}]: {mem.value} (similarity: {getattr(mem, 'score', 0)})" for mem in all_memories
    )
    if formatted:
        formatted = f"""
<memories>
{formatted}
</memories>"""

    # Prepare the system prompt with user memories and current time
    sys = system_prompt.format(user_info=formatted, time=datetime.now().isoformat())

    # Invoke the language model with the categorized memory tool
    msg = await llm.bind_tools([tools.categorize_and_upsert_memory]).ainvoke(
        [{"role": "system", "content": sys}, *state.messages],
        context=utils.split_model_and_provider(model),
    )
    return {"messages": [msg]}


async def request_confirmation(state: State, runtime: Runtime[Context]) -> dict:
    """Request user confirmation before storing memories."""
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"pending_memories": None}
    
    # Extract memory details for confirmation
    pending = []
    for tc in tool_calls:
        args = tc.get("args", {})
        memory_info = {
            "content": args.get("content", ""),
            "context": args.get("context", ""),
            "category": args.get("category", "other"),
            "tool_call": tc
        }
        pending.append(memory_info)
    
    # Format confirmation message
    memory_summaries = []
    for mem in pending:
        memory_summaries.append(f"- {mem['category'].title()}: {mem['content']}")
    
    confirmation_msg = f"""I'd like to store the following memories about you:

{chr(10).join(memory_summaries)}

Type 'accept' to save these memories, or anything else to reject them."""
    
    # Use interrupt to pause execution and request user input
    user_response = interrupt(confirmation_msg)
    
    return {
        "pending_memories": pending,
        "user_confirmation": user_response
    }


async def process_confirmation(state: State, runtime: Runtime[Context]) -> dict:
    """Process user confirmation and store or reject memories."""
    if not state.pending_memories:
        return {"messages": []}
    
    user_response = state.user_confirmation or ""
    
    if user_response.lower().strip() == "accept":
        # Store all pending memories
        saved_memories = []
        for memory in state.pending_memories:
            try:
                result = await tools.categorize_and_upsert_memory(
                    content=memory["content"],
                    context=memory["context"], 
                    category=memory["category"],
                    user_id=runtime.context.user_id,
                    store=cast(BaseStore, runtime.store),
                )
                saved_memories.append(result)
            except Exception as e:
                saved_memories.append(f"Error storing memory: {str(e)}")
        
        # Create tool result messages
        results = []
        for i, (memory, result) in enumerate(zip(state.pending_memories, saved_memories)):
            results.append({
                "role": "tool",
                "content": result,
                "tool_call_id": memory["tool_call"]["id"],
            })
        
        return {
            "messages": results,
            "pending_memories": None,
            "user_confirmation": None
        }
    else:
        # Reject memories
        results = []
        for memory in state.pending_memories:
            results.append({
                "role": "tool", 
                "content": "Memory storage rejected by user",
                "tool_call_id": memory["tool_call"]["id"],
            })
        
        return {
            "messages": results,
            "pending_memories": None,
            "user_confirmation": None
        }


def route_after_model(state: State):
    """Route based on whether there are tool calls."""
    msg = state.messages[-1]
    if getattr(msg, "tool_calls", None):
        return "request_confirmation"
    return END


def route_after_confirmation(state: State):
    """Always process the confirmation."""
    return "process_confirmation"


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the enhanced workflow
builder.add_node("call_model", call_model)
builder.add_node("request_confirmation", request_confirmation)
builder.add_node("process_confirmation", process_confirmation)

# Define the flow
builder.add_edge(START, "call_model")
builder.add_conditional_edges("call_model", route_after_model, ["request_confirmation", END])
builder.add_conditional_edges("request_confirmation", route_after_confirmation, ["process_confirmation"])
builder.add_edge("process_confirmation", "call_model")

graph = builder.compile()
graph.name = "EnhancedMemoryAgent"


__all__ = ["graph"]