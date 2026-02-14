"""Request and response models for the JSON API."""

from __future__ import annotations

from pydantic import BaseModel, Field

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
    # Each id is checked against the chosen model's vocabulary in the endpoint.
    token_ids: list[int] = Field(min_length=1, max_length=MAX_SEQUENCE_TOKENS)
    position: int = Field(ge=0)


class GenerateRequest(ModelRequest):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(default=0.7, gt=0.0, le=2.0)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    # Make the first new token the model's top-1 guess, so the answer to the prompt is visible.
    greedy_first: bool = False


class LensRequest(TokenIdsRequest):
    # Target the model's own top guess instead of the next token in token_ids (used when
    # that next token was sampled, so a random pick doesn't decide what the chart shows).
    follow_model: bool = False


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
    n_layer: int
    n_head: int
    steer_layers: list[int]
    steer_default: int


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
