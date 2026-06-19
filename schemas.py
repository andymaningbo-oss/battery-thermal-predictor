from pydantic import BaseModel
from typing import List

class PredictRequest(BaseModel):
    temperature: List[float]
    voltage: List[float]
    current: List[float]

class PredictResponse(BaseModel):
    prediction: List[float]
    alert: bool
    alert_threshold: float = 55.0
