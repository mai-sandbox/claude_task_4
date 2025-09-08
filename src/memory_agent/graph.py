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
llm = init_chat_model("claude-3-5-sonnet-20240620", model_provider="anthropic")


async def classify_message_category(messages: list, model) -> MemoryCategory:
    """Classify the category of recent messages to determine which memories to retrieve."""
    recent_messages = [m.content for m in messages[-3:] if hasattr(m, 'content')]
    combined_content = " ".join(recent_messages)
    
    classification_prompt = f"""
    Analyze the following conversation messages and classify them into one of these categories: personal, professional, or other.

    Messages: {combined_content}

    Guidelines:
    - Personal: Personal life, family, relationships, hobbies, health, personal goals
    - Professional: Work, career, business, skills, education, professional relationships  
    - Other: General knowledge, facts, preferences that don't fit personal/professional

    Respond with only one word: personal, professional, or other
    """
    
    response = await model.ainvoke([{"role": "user", "content": classification_prompt}])
    classification = response.content.strip().lower()
    
    if "personal" in classification:
        return MemoryCategory.PERSONAL
    elif "professional" in classification:
        return MemoryCategory.PROFESSIONAL
    else:
        return MemoryCategory.OTHER


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Classify the message category to determine which memories to retrieve
    message_category = await classify_message_category(state.messages, llm)
    
    # Retrieve memories from the relevant category
    memories = await cast(BaseStore, runtime.store).asearch(
        ("memories", user_id, message_category.value),
        query=str([m.content for m in state.messages[-3:]]),
        limit=10,
    )
    
    # If no memories found in the specific category, search other categories as fallback
    if not memories:
        all_memories = []
        for category in MemoryCategory:
            if category != message_category:
                cat_memories = await cast(BaseStore, runtime.store).asearch(
                    ("memories", user_id, category.value),
                    query=str([m.content for m in state.messages[-3:]]),
                    limit=3,
                )
                all_memories.extend(cat_memories)
        memories = all_memories[:10]  # Limit to 10 total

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


async def request_confirmation(state: State, runtime: Runtime[Context]):
    """Handle memory confirmation requests from the model."""
    # Extract tool calls from the last message
    tool_calls = getattr(state.messages[-1], "tool_calls", [])
    
    if not tool_calls:
        return {"messages": []}
    
    # Process confirmation requests
    results = []
    for tc in tool_calls:
        if tc["name"] == "request_memory_confirmation":
            # Classify the memory category
            args = tc["args"]
            content = args["content"]
            context = args["context"] 
            category = await tools.classify_memory_category(content, context, model=llm)
            
            # Generate confirmation message
            confirmation_msg = await tools.request_memory_confirmation(
                content, context, category
            )
            
            # Store pending memory in state
            pending_memory = {
                "content": content,
                "context": context,
                "category": category,
                "tool_call_id": tc["id"]
            }
            
            results.append({
                "role": "tool",
                "content": confirmation_msg,
                "tool_call_id": tc["id"],
            })
    
    return {"messages": results, "pending_memory": pending_memory}


async def handle_user_response(state: State, runtime: Runtime[Context]):
    """Handle user's response to memory confirmation."""
    if not state.pending_memory:
        return {"messages": []}
    
    # Get the last user message
    last_message = state.messages[-1]
    user_response = getattr(last_message, 'content', '').strip().lower()
    
    if user_response == 'accept':
        # User accepted, save the memory
        pending = state.pending_memory
        saved_memory = await tools.upsert_memory(
            content=pending["content"],
            context=pending["context"],
            category=pending["category"],
            user_id=runtime.context.user_id,
            store=cast(BaseStore, runtime.store),
            model=llm,
        )
        return {
            "messages": [{
                "role": "assistant", 
                "content": f"Memory saved successfully: {saved_memory}"
            }],
            "pending_memory": None
        }
    else:
        # User rejected the memory
        return {
            "messages": [{
                "role": "assistant",
                "content": "Memory was not saved as requested."
            }],
            "pending_memory": None
        }


def route_message(state: State):
    """Determine the next step based on the current state."""
    msg = state.messages[-1]
    
    # If there's a pending memory and the last message is from human, handle user response
    if state.pending_memory and hasattr(msg, 'type') and msg.type == "human":
        return "handle_user_response"
    
    # If the last message has tool calls for confirmation
    if getattr(msg, "tool_calls", None):
        tool_calls = getattr(msg, "tool_calls", [])
        if any(tc["name"] == "request_memory_confirmation" for tc in tool_calls):
            return "request_confirmation"
    
    # Otherwise, finish; user can send the next message
    return END


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Define the flow of the memory extraction process with confirmation
builder.add_node("call_model", call_model)
builder.add_node("request_confirmation", request_confirmation)
builder.add_node("handle_user_response", handle_user_response)

# Define the routing
builder.add_edge("__start__", "call_model")
builder.add_conditional_edges(
    "call_model", 
    route_message, 
    {
        "request_confirmation": "request_confirmation",
        "handle_user_response": "handle_user_response",
        END: END
    }
)
builder.add_edge("request_confirmation", END)
builder.add_edge("handle_user_response", END)
graph = builder.compile()
graph.name = "MemoryAgent"


__all__ = ["graph"]
