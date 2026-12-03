from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr


Language = Literal["en", "vi", "mixed"]
Mode = Literal["sparse", "dense", "hybrid", "hybrid_rerank"]
MODES = ("sparse", "dense", "hybrid", "hybrid_rerank")
Decision = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT", "CONFLICTING"]
EvidenceId = Annotated[str, Field(min_length=1, max_length=512)]


class SourceRef(BaseModel):
    page: int = Field(ge=1)
    bbox: tuple[float, float, float, float]


class Evidence(BaseModel):
    chunk_id: str
    document_id: str
    page_start: int
    page_end: int
    language: Language = "en"
    section: str
    type: str
    entities: list[str]
    text: str
    raw_text: str
    source_refs: list[SourceRef]
    parent_id: str | None = None


class Scope(BaseModel):
    cohort: str = "2024-2028"
    ay: str = "2024-2025"
    track: str | None = None
    conditions: list[str] = Field(default_factory=list)


class Fact(BaseModel):
    entity: str
    attribute: str
    value: int | float | str
    unit: str | None = None


class Observation(Fact):
    fact_id: str
    raw_value: str
    scope: Scope = Field(default_factory=Scope)
    evidence_id: str
    source_page: int


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=800)
    evidence_ids: list[EvidenceId] = Field(max_length=12)
    fact: Fact | None = None


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: Literal["en", "vi"]
    claims: list[Claim] = Field(max_length=12)
    missing: bool = False
    _model_version: str | None = PrivateAttr(default=None)


class Verification(BaseModel):
    status: Decision
    method: str
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    conflict_ids: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1200, pattern=r"\S")
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(SearchRequest):
    language: Literal["en", "vi"] | None = None


class VerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str = Field(min_length=1, max_length=800, pattern=r"\S")
    evidence_ids: list[EvidenceId] | None = Field(default=None, max_length=12)
