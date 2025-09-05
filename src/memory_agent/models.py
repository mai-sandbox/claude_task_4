"""Pydantic models for memory categorization and structured output."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class MemoryCategory(str, Enum):
    """Memory categories for classification."""
    PERSONAL = "personal"
    PROFESSIONAL = "professional" 
    OTHER = "other"


class MemoryClassification(BaseModel):
    """Classification for a memory with confidence score."""
    category: MemoryCategory = Field(
        description="The category of the memory"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence score for the classification (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Brief explanation of why this category was chosen"
    )


class MemoryToSave(BaseModel):
    """Memory to be saved with classification."""
    content: str = Field(
        description="The main content of the memory"
    )
    context: str = Field(
        description="Additional context for the memory"
    )
    category: MemoryCategory = Field(
        description="The category of the memory"
    )
    memory_id: Optional[str] = Field(
        default=None,
        description="ID for updating existing memory, None for new memory"
    )


class MemorySummary(BaseModel):
    """Summary of memories to be saved."""
    memories: List[MemoryToSave] = Field(
        description="List of memories to be saved"
    )
    
    
class MessageCategoryClassification(BaseModel):
    """Classification of message categories for memory retrieval."""
    categories: List[MemoryCategory] = Field(
        description="Relevant memory categories for the current message(s)"
    )
    reasoning: str = Field(
        description="Explanation of why these categories are relevant"
    )