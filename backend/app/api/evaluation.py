from typing import Literal, Optional

from fastapi import APIRouter
from app.schemas import EvaluationResponse
from app.services.evaluation import run_evaluation

router = APIRouter(prefix="/evaluation", tags=["evaluation"])

@router.post("/run", response_model=EvaluationResponse)
async def evaluate_rag(strategy: Optional[Literal["dense", "hybrid", "hybrid_rerank"]] = None):
    """Run the benchmark. `?strategy=dense|hybrid|hybrid_rerank`; omitted = configured default."""
    return await run_evaluation(strategy=strategy)
