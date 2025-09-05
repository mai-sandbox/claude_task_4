"""Graphs that extract memories on a schedule."""

import asyncio
import logging
from datetime import datetime
from typing import cast

from langchain.chat_models import init_chat_model
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.checkpoint.memory import InMemorySaver

from . import tools, utils
from .context import Context
from .state import State
from .models import MessageCategoryClassification, MemoryCategory
from . import prompts

logger = logging.getLogger(__name__)

# Initialize the language model to be used for memory extraction
llm = init_chat_model()


async def classify_message_categories(state: State, runtime: Runtime[Context]) -> dict:
    """Classify what memory categories are relevant for the current conversation."""
    model = runtime.context.model
    
    # Use structured output to classify message categories
    llm_with_classification = llm.with_structured_output(MessageCategoryClassification)
    
    # Prepare messages for classification
    recent_messages = [m.content for m in state.messages[-3:] if hasattr(m, 'content')]
    classification_prompt = prompts.CATEGORY_CLASSIFICATION_PROMPT.format(
        messages=str(recent_messages)
    )
    
    # Get category classification
    classification = await llm_with_classification.ainvoke(
        [{"role": "system", "content": classification_prompt}],
        context=utils.split_model_and_provider(model),
    )
    
    return {"relevant_categories": classification.categories}


async def call_model(state: State, runtime: Runtime[Context]) -> dict:
    """Extract the user's state from the conversation and update the memory."""
    user_id = runtime.context.user_id
    model = runtime.context.model
    system_prompt = runtime.context.system_prompt

    # Get relevant categories from state (set by classify_message_categories)
    relevant_categories = state.relevant_categories or [MemoryCategory.PERSONAL, MemoryCategory.PROFESSIONAL, MemoryCategory.OTHER]
    
    # Retrieve memories from all relevant categories
    all_memories = []
    query = str([m.content for m in state.messages[-3:]])
    
    for category in relevant_categories:
        try:
            category_memories = await cast(BaseStore, runtime.store).asearch(
                ("memories", user_id, category.value),
                query=query,
                limit=5,  # Limit per category to prevent context overflow
            )
            all_memories.extend(category_memories)
        except Exception as e:
            logger.warning(f"Failed to retrieve memories for category {category.value}: {e}")
            continue
    
    # Sort all memories by similarity score and take top 10
    all_memories.sort(key=lambda x: x.score or 0, reverse=True)
    memories = all_memories[:10]

    # Format memories for inclusion in the prompt
    formatted = "\n".join(
        f"[{mem.value.get('category', 'unknown')} - {mem.key}]: {mem.value.get('content', mem.value)} (similarity: {mem.score})" 
        for mem in memories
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


async def store_memory(state: State, runtime: Runtime[Context]):
    # Extract tool calls from the last message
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
        # If there are tool calls, we need to store memories
        return "store_memory"
    # Otherwise, finish; user can send the next message
    return END


def should_classify_categories(state: State):
    """Determine if we need to classify categories or can proceed with existing ones."""
    # If we don't have relevant categories yet, classify them first
    if state.relevant_categories is None:
        return "classify_categories"
    # Otherwise proceed to call the model
    return "call_model"


# Create the graph + all nodes
builder = StateGraph(State, context_schema=Context)

# Add nodes
builder.add_node("classify_categories", classify_message_categories)
builder.add_node("call_model", call_model)
builder.add_node("store_memory", store_memory)

# Define the flow of the memory extraction process
builder.add_conditional_edges("__start__", should_classify_categories, ["classify_categories", "call_model"])
builder.add_edge("classify_categories", "call_model")
builder.add_conditional_edges("call_model", route_message, ["store_memory", END])
# Right now, we're returning control to the user after storing a memory
# Depending on the model, you may want to route back to the model
# to let it first store memories, then generate a response
builder.add_edge("store_memory", "call_model")

# Compile with checkpointer to enable interrupts
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
graph.name = "MemoryAgent"


__all__ = ["graph"]
