"""Structured output schema for LLM review labeling."""
from enum import Enum

from pydantic import BaseModel, Field

from taxonomy import TOPIC_NAMES

# Build the Topic enum from the taxonomy, so both always stay in sync
Topic = Enum("Topic", {name: name for name in TOPIC_NAMES}, type=str)


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class Urgency(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class ReviewLabel(BaseModel):
    topic: Topic = Field(description="The single primary topic of the review")
    sentiment: Sentiment
    urgency: Urgency = Field(
        description="high = money blocked/lost or no account access; "
        "medium = significant friction; low = minor issue or general opinion"
    )
    summary: str = Field(description="One-sentence summary of the review, max 20 words")