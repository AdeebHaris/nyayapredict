import asyncio
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

from app.services.outcome_service import outcome_service
from app.services.duration_service import duration_service
from app.services.precedent_service import precedent_service

router = APIRouter()


class OutcomeRequest(BaseModel):
    petition_text: str = Field(..., description="Facts and statutory grounds of the case")
    court: str = "Supreme Court of India"
    category: str = "Civil & Appellate"

class DurationRequest(BaseModel):
    court: str = "Supreme Court of India"
    bench_type: str = "Single Judge"
    category: str = "Property & Real Estate"
    petitioner_type: str = "Individual Citizen"
    statute_count: Optional[int] = 2
    precedent_citations_count: Optional[int] = 4
    procedural_tier_count: Optional[int] = 2
    has_interim_stay: Optional[int] = 0
    word_count: Optional[int] = 2000


class PrecedentCase(BaseModel):
    case_id: str
    court: str
    category: str
    bench_type: Optional[str] = ""
    snippet: str
    full_ratio: str
    outcome_label: int
    outcome_desc: str
    duration_years: float
    filing_year: int
    decision_year: int
    statutes: str
    similarity_score: float = 0.0


class PrecedentSearchResponse(BaseModel):
    retrieved_cases: List[Dict[str, Any]]
    legal_analysis: str
    query_used: str
    total_returned: int
    index_size: int
    rag_enabled: bool

class AnalysisStreamRequest(BaseModel):
    query: str
    cases: List[Dict[str, Any]]


@router.post("/predict/outcome")
async def predict_outcome(req: OutcomeRequest):
    try:
        result = await asyncio.to_thread(
            outcome_service.predict,
            petition_text=req.petition_text,
            court=req.court,
            category=req.category
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Outcome inference error: {str(e)}")

@router.post("/predict/duration")
async def predict_duration(req: DurationRequest):
    try:
        result = duration_service.predict(
            court=req.court,
            bench_type=req.bench_type,
            category=req.category,
            petitioner_type=req.petitioner_type,
            statute_count=req.statute_count or 2,
            precedent_citations_count=req.precedent_citations_count or 4,
            procedural_tier_count=req.procedural_tier_count or 2,
            has_interim_stay=req.has_interim_stay or 0,
            word_count=req.word_count or 2000
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Duration prediction error: {str(e)}")

@router.get("/precedents/search")
async def search_precedents(
    court: Optional[str] = Query(None, description="Filter by court name"),
    category: Optional[str] = Query(None, description="Filter by legal category"),
    query: Optional[str] = Query(None, description="Semantic search query"),
    limit: int = Query(25, ge=1, le=100, description="Max results to return")
):
    try:
        retrieved_cases = await asyncio.to_thread(
            precedent_service.retrieve,
            query=query,
            court=court,
            category=category,
            k=limit
        )
        return {
            "retrieved_cases": retrieved_cases,
            "legal_analysis": "",
            "query_used": query or "",
            "total_returned": len(retrieved_cases),
            "index_size": precedent_service._index.ntotal if (precedent_service._loaded and precedent_service._index) else 56106,
            "rag_enabled": precedent_service._groq_async is not None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Precedent retrieval error: {str(e)}")


@router.post("/precedents/analyze-stream")
async def analyze_precedents_stream(req: AnalysisStreamRequest):
    if not req.query or not req.cases:
        raise HTTPException(status_code=400, detail="Query and cases are required for analysis.")
    return StreamingResponse(
        precedent_service.stream_analysis(req.query, req.cases),
        media_type="text/plain"
    )

@router.get("/courts/stats")
async def get_court_stats():
    return {
        "total_judgments": 56106,
        "high_courts": 25,
        "tribunals": 12,
        "active_models": [
            "InLegalBERT-v1-FineTuned",
            "CourtDuration-GradientBoost-v1",
            "FAISS-NomicEmbed-PrecedentIndex-v3",
        ]
    }
