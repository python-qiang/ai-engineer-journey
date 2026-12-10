"""Pydantic models shared by Week 3 (01a-05a). ReviewAnalysis has the same shape as the 04c JSON."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Sentiment(str, Enum):
    POSITIVE = "正面"
    NEGATIVE = "负面"
    NEUTRAL = "中性"


class ReviewAnalysis(BaseModel):
    """Sentiment analysis of one product review (04c schema)."""

    model_config = ConfigDict(extra="forbid")

    sentiment: Sentiment = Field(
        description="评论的整体情感; 没有明显褒贬、只陈述事实时取 中性"
    )
    reason: str = Field(
        min_length=1, max_length=30, description="判断理由, 不超过 30 个字"
    )
    keywords: list[str] = Field(
        min_length=1, max_length=3, description="1 到 3 个关键词"
    )

    @field_validator("keywords")
    @classmethod
    def keywords_distinct_and_non_empty(cls, keywords):
        cleaned = [k.strip() for k in keywords]
        if any(not k for k in cleaned):
            raise ValueError("keywords must not contain empty strings")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("keywords must be distinct")
        return cleaned


class Aspect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="评价的方面, 如 物流、音质、客服")
    sentiment: Sentiment


class ProductReview(BaseModel):
    """A structured product review with a nested aspect list (01a nested-model exercise)."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=40)
    rating: int = Field(ge=1, le=5, description="1-5 星")
    sentiment: Sentiment
    summary: str = Field(max_length=80)
    aspects: list[Aspect] = Field(default_factory=list)

    @model_validator(mode="after")
    def rating_matches_sentiment(self):
        if self.rating >= 4 and self.sentiment is Sentiment.NEGATIVE:
            raise ValueError(
                f"rating {self.rating} contradicts sentiment {self.sentiment.value}"
            )
        if self.rating <= 2 and self.sentiment is Sentiment.POSITIVE:
            raise ValueError(
                f"rating {self.rating} contradicts sentiment {self.sentiment.value}"
            )
        return self
