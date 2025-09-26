from fastapi import APIRouter, HTTPException, Depends

from app.schemas import (
    HealthResponse,
    TrainRequest, TrainResponse,
    PredictRequest, PredictResponse, PredictItem,
    PSIRequest, PSIResponse, PSIResultBucket,
    KSRequest, KSResponse,
    StatsRequest, StatsResponse
)
from app.models.registry import save_model, load_model, list_models
from app.services.anomaly import AnomalyService
from app.security import api_key_auth, rate_limiter

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok"}

@router.get("/models", dependencies=[Depends(api_key_auth), Depends(rate_limiter("models", 60, 120))])
async def models():
    return list_models()

@router.post(
    "/models/{model_id}/train",
    response_model=TrainResponse,
    dependencies=[Depends(api_key_auth), Depends(rate_limiter("train", 60, 60))],
)
async def train_model(model_id: str, req: TrainRequest):
    pipe = AnomalyService.train_iforest(req.values, req.contamination)
    info = save_model(model_id, pipe, n_train=len(req.values), contamination=req.contamination)
    return {
        "model_id": info["model_id"],
        "n_train": info["n_train"],
        "contamination": info["contamination"],
        "created_at": info["created_at"],
    }

@router.post(
    "/models/{model_id}/predict",
    response_model=PredictResponse,
    dependencies=[Depends(api_key_auth), Depends(rate_limiter("predict", 60, 600))],
)
async def predict(model_id: str, req: PredictRequest):
    method = req.method

    if method == "iforest":
        pipe = load_model(model_id)
        if pipe is None:
            raise HTTPException(status_code=404, detail="Model not found. Train it first or use method='zscore'.")
        out = AnomalyService.predict_iforest(pipe, req.values)
        return {
            "model_id": model_id,
            "method": method,
            "results": [PredictItem(value=o.value, score=o.score, is_anomaly=o.is_anomaly) for o in out]
        }
    else:
        out = AnomalyService.predict_zscore(req.values, req.z_threshold)
        return {
            "model_id": None,
            "method": "zscore",
            "results": [PredictItem(value=o.value, score=o.score, is_anomaly=o.is_anomaly) for o in out]
        }

@router.post(
    "/drift/psi",
    response_model=PSIResponse,
    dependencies=[Depends(api_key_auth), Depends(rate_limiter("psi", 60, 120))],
)
async def drift_psi(req: PSIRequest):
    total, buckets = AnomalyService.psi(req.baseline, req.current, req.bins)
    return {
        "psi": total,
        "buckets": [
            PSIResultBucket(left=l, right=r, base_share=bs, curr_share=cs, psi=p)
            for (l, r, bs, cs, p) in buckets
        ]
    }

@router.post(
    "/drift/ks",
    response_model=KSResponse,
    dependencies=[Depends(api_key_auth), Depends(rate_limiter("ks", 60, 120))],
)
async def drift_ks(req: KSRequest):
    d, crit = AnomalyService.ks(req.baseline, req.current)
    return {"d_stat": d, "critical_5pct": crit}

@router.post(
    "/stats",
    response_model=StatsResponse,
    dependencies=[Depends(api_key_auth), Depends(rate_limiter("stats", 60, 600))],
)
async def stats(req: StatsRequest):
    return AnomalyService.stats(req.values)
