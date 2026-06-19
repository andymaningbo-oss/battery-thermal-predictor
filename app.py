"""Production-ready Battery Thermal Predictor API"""
import os, time, json, hashlib, secrets
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException, Security, Depends, Request
from fastapi.security import APIKeyHeader, APIKeyQuery
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, validator
from typing import List, Optional
from contextlib import asynccontextmanager
import logging

from model import ThermalPredictor

# ===== Logging =====
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ===== Config =====
API_KEYS_FILE = Path(__file__).parent / 'api_keys.json'
RATE_LIMIT = 60  # requests per minute per key
USAGE_LOG = Path(__file__).parent / 'usage.jsonl'

# ===== Auth =====
api_key_header = APIKeyHeader(name='X-API-Key', auto_error=False)
api_key_query = APIKeyQuery(name='api_key', auto_error=False)


def init_api_keys():
    """Create default admin key if none exists"""
    if not API_KEYS_FILE.exists():
        admin_key = f"atk_{secrets.token_urlsafe(32)}"
        API_KEYS_FILE.write_text(json.dumps({
            admin_key: {
                "name": "admin",
                "tier": "premium",
                "rate_limit": 120,
                "created": datetime.now().isoformat(),
                "active": True
            }
        }, indent=2))
        logger.info(f"Generated admin API key: {admin_key}")
        print(f"\n{'='*60}")
        print(f"  ADMIN API KEY: {admin_key}")
        print(f"  Store this securely! It won't be shown again.")
        print(f"{'='*60}\n")


def load_api_keys():
    if API_KEYS_FILE.exists():
        return json.loads(API_KEYS_FILE.read_text())
    return {}


def save_api_keys(keys):
    API_KEYS_FILE.write_text(json.dumps(keys, indent=2))


async def get_api_key(
    header_key: Optional[str] = Security(api_key_header),
    query_key: Optional[str] = Security(api_key_query)
):
    key = header_key or query_key
    if not key:
        raise HTTPException(401, "Missing API key. Pass via X-API-Key header or api_key query param.")
    
    keys = load_api_keys()
    if key not in keys or not keys[key].get('active', True):
        raise HTTPException(401, "Invalid or disabled API key.")
    
    return key


# ===== Rate Limiting (in-memory, per-process) =====
rate_store: dict[str, list[float]] = {}


def check_rate_limit(api_key: str):
    limit = load_api_keys().get(api_key, {}).get('rate_limit', RATE_LIMIT)
    now = time.time()
    minute_ago = now - 60
    if api_key not in rate_store:
        rate_store[api_key] = []
    rate_store[api_key] = [t for t in rate_store[api_key] if t > minute_ago]
    if len(rate_store[api_key]) >= limit:
        raise HTTPException(429, f"Rate limit exceeded ({limit}/min). Upgrade your plan or wait.")
    rate_store[api_key].append(now)


def log_usage(api_key: str, endpoint: str, success: bool, error: str = ""):
    entry = {
        "time": datetime.now().isoformat(),
        "key": api_key[:12] + "...",  # partial key for privacy
        "endpoint": endpoint,
        "success": success,
        "error": error
    }
    with open(USAGE_LOG, 'a') as f:
        f.write(json.dumps(entry) + '\n')


# ===== Models =====
class PredictRequest(BaseModel):
    temperature: List[float] = Field(..., description="Last N temperature readings (Celsius)")
    voltage: List[float] = Field(..., description="Last N voltage readings (Volts)")
    current: List[float] = Field(..., description="Last N current readings (Amps)")
    alert_threshold: Optional[float] = Field(55.0, description="Overheat alert threshold (Celsius)")

    @validator('temperature', 'voltage', 'current')
    def check_non_empty(cls, v):
        if len(v) == 0:
            raise ValueError('Sequence must not be empty')
        return v


class PredictResponse(BaseModel):
    success: bool
    prediction: List[float] = Field(..., description="Predicted temperatures for next N steps")
    steps: int = Field(..., description="Number of prediction steps")
    alert: bool = Field(..., description="Whether predicted temp exceeds threshold")
    alert_threshold: float
    max_predicted: float = Field(..., description="Maximum predicted temperature")


class HealthResponse(BaseModel):
    status: str
    model: str
    n_past: int
    n_future: int
    uptime_seconds: float


class KeyCreateRequest(BaseModel):
    name: str
    tier: str = "standard"  # standard / premium / enterprise
    rate_limit: int = 60


class KeyResponse(BaseModel):
    api_key: str
    name: str
    tier: str
    rate_limit: int
    created: str


class UsageStatsResponse(BaseModel):
    total_requests: int
    successful: int
    failed: int
    by_hour: dict


# ===== App =====
predictor: ThermalPredictor = None
start_time: float = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, start_time
    _base = os.path.dirname(os.path.abspath(__file__))
    predictor = ThermalPredictor(
        model_path=os.path.join(_base, "temp_predictor.pt"),
        scalers_path=os.path.join(_base, "scalers.pkl")
    )
    start_time = time.time()
    init_api_keys()
    logger.info(f"Model loaded: n_past={predictor.n_past}, n_future={predictor.n_future}")
    yield


app = FastAPI(
    title="Battery Thermal Predictor API",
    description="""
## 🔋 电池温度预测 API

基于 LSTM 深度学习模型，输入电池历史温度/电压/电流数据，预测未来温度变化趋势。

### 功能
- **温度预测**：根据历史数据预测未来 N 步温度
- **过热预警**：自动判断预测温度是否超过阈值
- **多客户支持**：API Key 认证 + 频率限制

### 使用方式
1. 联系管理员获取 API Key
2. 在请求头中携带 `X-API-Key: your_key`
3. 调用 `/predict` 接口获取预测结果
    """,
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files for analysis frontend
_static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(_static_dir):
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")


@app.get("/", include_in_schema=False)
async def root():
    """Redirect to analysis frontend"""
    index = os.path.join(_static_dir, "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return RedirectResponse("/docs")


# ===== Endpoints =====
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        model="LSTM-Full",
        n_past=predictor.n_past,
        n_future=predictor.n_future,
        uptime_seconds=round(time.time() - start_time, 1)
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict(req: PredictRequest, api_key: str = Depends(get_api_key)):
    """
    预测未来温度
    
    输入过去 N 步的温度、电压、电流序列，返回未来 N 步的温度预测。
    """
    check_rate_limit(api_key)
    endpoint = "/predict"
    
    try:
        expected = predictor.n_past
        if len(req.temperature) != expected or len(req.voltage) != expected or len(req.current) != expected:
            log_usage(api_key, endpoint, False, f"Expected {expected} values, got {len(req.temperature)}/{len(req.voltage)}/{len(req.current)}")
            raise HTTPException(400, f"Each sequence must have exactly {expected} values (got {len(req.temperature)}/{len(req.voltage)}/{len(req.current)})")
        
        pred = predictor.predict(req.temperature, req.voltage, req.current)
        alert = any(p > req.alert_threshold for p in pred)
        max_pred = max(pred)
        
        log_usage(api_key, endpoint, True)
        logger.info(f"Predict OK | key={api_key[:8]}... | max_pred={max_pred:.2f} | alert={alert}")
        
        return PredictResponse(
            success=True,
            prediction=pred,
            steps=len(pred),
            alert=alert,
            alert_threshold=req.alert_threshold,
            max_predicted=round(max_pred, 4)
        )
    
    except HTTPException:
        raise
    except Exception as e:
        log_usage(api_key, endpoint, False, str(e))
        logger.error(f"Predict FAIL | key={api_key[:8]}... | err={e}")
        raise HTTPException(500, f"Internal error: {str(e)}")


@app.post("/admin/keys", response_model=KeyResponse, tags=["Admin"])
async def create_key(req: KeyCreateRequest, api_key: str = Depends(get_api_key)):
    """创建新的 API Key（需要管理员权限）"""
    keys = load_api_keys()
    caller_tier = keys.get(api_key, {}).get('tier', '')
    if caller_tier != 'premium' and caller_tier != 'enterprise':
        raise HTTPException(403, "Only premium/enterprise keys can create new keys")
    
    new_key = f"atk_{secrets.token_urlsafe(32)}"
    keys[new_key] = {
        "name": req.name,
        "tier": req.tier,
        "rate_limit": req.rate_limit,
        "created": datetime.now().isoformat(),
        "active": True
    }
    save_api_keys(keys)
    logger.info(f"Key created | by={api_key[:8]}... | name={req.name} | tier={req.tier}")
    
    return KeyResponse(
        api_key=new_key,
        name=req.name,
        tier=req.tier,
        rate_limit=req.rate_limit,
        created=keys[new_key]["created"]
    )


@app.get("/admin/usage", response_model=UsageStatsResponse, tags=["Admin"])
async def get_usage(api_key: str = Depends(get_api_key)):
    """查看使用统计（需要管理员权限）"""
    keys = load_api_keys()
    caller_tier = keys.get(api_key, {}).get('tier', '')
    if caller_tier not in ('premium', 'enterprise'):
        raise HTTPException(403, "Only premium/enterprise keys can view usage stats")
    
    if not USAGE_LOG.exists():
        return UsageStatsResponse(total_requests=0, successful=0, failed=0, by_hour={})
    
    lines = USAGE_LOG.read_text().strip().split('\n')
    total = len(lines)
    success = sum(1 for l in lines if '"success": true' in l)
    failed = total - success
    
    by_hour = {}
    for l in lines:
        try:
            entry = json.loads(l)
            hour = entry['time'][:13]
            by_hour[hour] = by_hour.get(hour, 0) + 1
        except:
            pass
    
    return UsageStatsResponse(
        total_requests=total,
        successful=success,
        failed=failed,
        by_hour=by_hour
    )


@app.get("/admin/keys", tags=["Admin"])
async def list_keys(api_key: str = Depends(get_api_key)):
    """列出所有 API Key（需要管理员权限）"""
    keys = load_api_keys()
    caller_tier = keys.get(api_key, {}).get('tier', '')
    if caller_tier not in ('premium', 'enterprise'):
        raise HTTPException(403, "Only premium/enterprise keys can list keys")
    
    # Return masked keys
    result = []
    for k, v in keys.items():
        result.append({
            "key": k[:12] + "...",
            "name": v["name"],
            "tier": v["tier"],
            "rate_limit": v["rate_limit"],
            "created": v["created"],
            "active": v["active"]
        })
    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
