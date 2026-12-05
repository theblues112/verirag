from typing import Literal
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PrivateAttr, field_validator

Language = Literal["en", "vi", "mixed", "unknown"]
Mode = Literal["sparse", "dense", "hybrid", "hybrid_rerank"]
Expansion = Literal["off", "dictionary", "translation"]
MODES = ("sparse", "dense", "hybrid", "hybrid_rerank")


class Block(BaseModel):
    text: str
    raw_text: str
    content_type: str
    language: Language = "unknown"
    source_locator: dict
    section: str | None = None

    @field_validator("source_locator")
    @classmethod
    def check_locator(cls, value):
        kind = value.get("kind")
        if kind == "pdf" and type(value.get("page")) is int and value["page"] > 0:
            return value
        if kind == "docx" and type(value.get("block")) is int and value["block"] > 0:
            return value
        if (kind == "lines" and type(value.get("start")) is int and type(value.get("end")) is int
                and 0 < value["start"] <= value["end"]):
            return value
        raise ValueError("Invalid evidence source locator")


class Evidence(Block):
    chunk_id: str
    document_id: str
    document_version: int
    parent_id: str | None = None


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=800)
    evidence_ids: list[str] = Field(max_length=12)


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    language: Literal["en", "vi"]
    claims: list[Claim] = Field(max_length=12)
    missing: bool = False
    abstention_reason: str | None = None
    _model_version: str | None = PrivateAttr(default=None)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    collection_id: str
    document_ids: list[str] | None = Field(default=None, max_length=100)


class SearchRequest(Selection):
    question: str = Field(min_length=1, max_length=1200, pattern=r"\S")
    mode: Mode = Field(default="dense", validation_alias=AliasChoices("mode", "retrieval_mode"))
    expansion: Expansion = "off"
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(SearchRequest):
    response_language: Literal["auto", "en", "vi"] = "auto"
    answering_mode: Literal["strict", "assisted"] = "strict"
    architecture: Literal["v27", "evidence_first"] = "v27"


class VerifyRequest(Selection):
    claim: str = Field(min_length=1, max_length=800, pattern=r"\S")
    evidence_ids: list[str] | None = Field(default=None, max_length=12)
