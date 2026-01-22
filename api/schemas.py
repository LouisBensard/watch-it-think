"""Request and response models for the JSON API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from model.gpt import GPT2_VOCAB_SIZE

MAX_PROMPT_TOKENS = 256
MAX_NEW_TOKENS = 40
# Inspection endpoints take a prompt plus its generated continuation.
MAX_SEQUENCE_TOKENS = MAX_PROMPT_TOKENS + MAX_NEW_TOKENS
MAX_STRENGTH = 8
MAX_CONCEPT_CHARS = 80
# A cheap pre-check before tokenising; the real limit is MAX_PROMPT_TOKENS.
MAX_PROMPT_CHARS = 20_000


class ModelRequest(BaseModel):
    model: str = Field(min_length=1, max_length=64)


class TokenIdsRequest(ModelRequest):
    token_ids: list[int] = Field(min_length=1, max_length=MAX_SEQUENCE_TOKENS)
    position: int = Field(ge=0)

    @field_validator("token_ids")
    @classmethod
    def _in_vocab(cls, ids: list[int]) -> list[int]:
        if any(not 0 <= t < GPT2_VOCAB_SIZE for t in ids):
            raise ValueError(f"token ids must be in [0, {GPT2_VOCAB_SIZE})")
        return ids


class GenerateRequest(ModelRequest):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(default=0.7, gt=0.0, le=2.0)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class LensRequest(TokenIdsRequest):
    pass


class AttentionRequest(TokenIdsRequest):
    layer: int = Field(ge=0)
    head: int = Field(ge=0)


class InductionSequenceRequest(ModelRequest):
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class SteerRequest(ModelRequest):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    toward: str = Field(min_length=1, max_length=MAX_CONCEPT_CHARS)
    away: str = Field(min_length=1, max_length=MAX_CONCEPT_CHARS)
    layer: int = Field(ge=1)
    strength: int = Field(ge=-MAX_STRENGTH, le=MAX_STRENGTH)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class ModelInfo(BaseModel):
    id: str
    label: str


class TokenProbOut(BaseModel):
    id: int
    token: str
    prob: float


class LensLayerOut(BaseModel):
    layer: int
    top: list[TokenProbOut]


class LensResponse(BaseModel):
    layers: list[LensLayerOut]
    target: str
    target_id: int
    target_prob_by_layer: list[float]


class AttendedTokenOut(BaseModel):
    text: str
    weight: float


class AttentionResponse(BaseModel):
    tokens: list[AttendedTokenOut]


class HeadsResponse(BaseModel):
    scores: list[list[float]]
    induction: list[str]


class InductionSequenceResponse(BaseModel):
    token_ids: list[int]
    tokens: list[str]
    query_position: int


class SteerResponse(BaseModel):
    baseline: str
    steered: str
