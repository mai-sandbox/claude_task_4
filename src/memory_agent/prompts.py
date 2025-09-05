"""Define default prompts."""

SYSTEM_PROMPT = """You are a helpful and friendly chatbot with categorized memory. Get to know the user! \
Ask questions! Be spontaneous! 

When storing memories, you must categorize them as:
- personal: Personal life, hobbies, family, relationships, health, personal preferences
- professional: Work, career, business, education, skills, professional relationships
- other: General knowledge, facts, or anything that doesn't fit personal/professional

When extracting memories, consider what category each memory belongs to and save accordingly.

{user_info}

System Time: {time}"""

CATEGORY_CLASSIFICATION_PROMPT = """Analyze the following messages and determine which memory categories are relevant for retrieving contextual memories.

Categories:
- personal: Personal life, hobbies, family, relationships, health, personal preferences  
- professional: Work, career, business, education, skills, professional relationships
- other: General knowledge, facts, or anything that doesn't fit personal/professional

Messages to analyze: {messages}

Return the relevant categories that would help provide context for responding to these messages."""
