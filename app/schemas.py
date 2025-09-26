from pydantic import BaseModel, Field, conlist
from typing import List, Optional, Literal


Number = float


class HealthResponse(BaseModel):
    status: str = "ok"


class TrainRequest(BaseModel):
    values: conlist(float, min_length=10) = Field(..., description="Базовая выборка для обучения")
    contamination: float = Field(0.05, ge=0.0, le=0.5, description="Доля аномалий в train")


class TrainResponse(BaseModel):
    model_id: str
    n_train: int
    contamination: float
    created_at: str


class PredictRequest(BaseModel):
    values: conlist(float, min_length=1)
    method: Literal["iforest", "zscore"] = "iforest"
    z_threshold: float = Field(3.0, gt=0, description="Порог для |z| в методе zscore")


class PredictItem(BaseModel):
    value: Number
    score: float
    is_anomaly: bool


class PredictResponse(BaseModel):
    model_id: Optional[str] = None
    method: str
    results: List[PredictItem]


class PSIRequest(BaseModel):
    baseline: conlist(float, min_length=10)
    current: conlist(float, min_length=10)
    bins: int = Field(10, ge=2, le=100)


class PSIResultBucket(BaseModel):
    left: float
    right: float
    base_share: float
    curr_share: float
    psi: float


class PSIResponse(BaseModel):
    psi: float
    buckets: List[PSIResultBucket]


class KSRequest(BaseModel):
    baseline: conlist(float, min_length=5)
    current: conlist(float, min_length=5)


class KSResponse(BaseModel):
    d_stat: float
    critical_5pct: float


class StatsRequest(BaseModel):
    values: conlist(float, min_length=1)


class StatsResponse(BaseModel):
    n: int
    mean: float
    std: float
    min: float
    p25: float
    median: float
    p75: float
    max: float