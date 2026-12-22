# This is the contract for the entire project which includes the Claim-level NLI verdict

from typing import Literal
from pydantic import BaseModel, Field

Verdict = Literal["SUPPORTED", "CONFLICTING", "UNSUPPORTED"]

class Passage(BaseModel):
    doc_id:str
    chunck_id:str
    version: str = "unknown"
    text:str

class ClaimCheck(BaseModel):
    claim:str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    verdict: Verdict
    rationale: str

class ResearchReport(BaseModel):
    question:str
    answer:str
    claims: list[ClaimCheck] = Field(default_factory=list)
    abstained: bool = False #if model refused to answer because passages didn't contain enough information
    prompt_version: str = "baseline_v1"


    