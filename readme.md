# 🔋 Battery Thermal Predictor API

基于 LSTM 深度学习模型的电池温度预测服务。输入历史温度/电压/电流序列，预测未来温度趋势，支持过热预警。

## 核心功能

- **温度预测**：输入过去 30 个时间步的温度、电压、电流数据，预测未来 20 步温度走势
- **过热预警**：可配置阈值（默认 55°C），预测温度超限自动告警
- **多租户管理**：API Key 认证 + 分级限流（standard / premium / enterprise）
- **数据可视化**：内置 Web 前端，支持 CSV 上传、图表展示、报告导出

## 技术架构

```
thermal_api/
├── app.py                # FastAPI 主应用（路由、认证、限流、管理接口）
├── model.py              # LSTM 模型定义 + 预测器封装
├── schemas.py            # Pydantic 数据模型（基础版）
├── temp_predictor.pt     # 训练好的 LSTM 模型权重
├── scalers.pkl           # 数据标准化器（sklearn MinMaxScaler）
├── api_keys.json         # API Key 存储
├── requirements.txt      # Python 依赖
├── dockerfile            # Docker 部署文件
├── static/
│   └── index.html        # 数据分析前端（CSV上传 + Chart.js 可视化）
└── api.log               # 运行日志
```

### 模型详情

| 参数 | 值 |
|---|---|
| 模型类型 | LSTM（2层，hidden=64） |
| 输入特征 | 3维（温度、电压、电流） |
| 输入步长 | 30 个时间步 |
| 输出步长 | 20 个时间步 |
| 训练数据 | NASA / 马里兰大学公开电池数据集 |
| 框架 | PyTorch |

### 预测流程

```
原始数据 (temp, voltage, current)
    ↓ MinMaxScaler 标准化
    ↓ LSTM 前向推理
    ↓ inverse_transform 反标准化
预测温度序列 (20步)
    ↓ 阈值判断
过热预警 yes/no
```

## 快速开始

### 环境要求

- Python 3.11+
- 依赖：见 `requirements.txt`

### 安装

```bash
cd thermal_api
pip install -r requirements.txt
```

### 启动服务

```bash
python app.py
# 或
uvicorn app:app --host 0.0.0.0 --port 8000
```

首次启动会自动生成管理员 API Key，打印在终端中，请妥善保存。

### 访问

| 地址 | 说明 |
|---|---|
| `http://localhost:8000/` | 数据分析前端（CSV上传 + 可视化） |
| `http://localhost:8000/docs` | Swagger API 文档 |
| `http://localhost:8000/health` | 健康检查 |

## API 接口

### 1. 温度预测

```http
POST /predict
Headers: X-API-Key: <your_api_key>
Content-Type: application/json

{
  "temperature": [25.1, 25.3, 25.8, ...],   // 30个历史温度值 (°C)
  "voltage": [3.72, 3.71, 3.70, ...],        // 30个历史电压值 (V)
  "current": [1.2, 1.3, 1.1, ...],           // 30个历史电流值 (A)
  "alert_threshold": 55.0                      // 可选，默认55°C
}
```

**响应：**

```json
{
  "success": true,
  "prediction": [26.1, 26.5, 27.0, ...],
  "steps": 20,
  "alert": false,
  "alert_threshold": 55.0,
  "max_predicted": 28.3
}
```

### 2. 健康检查

```http
GET /health
```

### 3. 管理接口（需 premium/enterprise 权限）

| 接口 | 方法 | 说明 |
|---|---|---|
| `/admin/keys` | POST | 创建新 API Key |
| `/admin/keys` | GET | 列出所有 Key（脱敏） |
| `/admin/usage` | GET | 查看使用统计 |

## Docker 部署

```bash
docker build -t thermal-api .
docker run -p 8000:8000 thermal-api
```

## 前端使用

1. 打开 `http://localhost:8000/`
2. 填入 API Key
3. 上传 CSV 文件（需包含 temperature、voltage、current 列）
4. 点击预测，查看图表和摘要
5. 支持导出 CSV 和打印报告

## 目标应用场景

- **换电站**：电池快充过程温度预测，预防热失控
- **储能电站**：电池簇温度趋势监控，优化热管理策略
- **新能源车企**：BMS 数据分析，辅助热管理算法验证
- **电池回收**：退役电池健康度评估中的温度行为分析

## 安全说明

- API Key 存储在本地 `api_keys.json`，不联网
- 使用记录记录在 `usage.jsonl`（Key 脱敏）
- CORS 默认全开（`*`），生产环境建议限制来源
- 模型推理不存储用户数据

## 待办

- [ ] 部署到云服务器（AWS/阿里云）或内网穿透做客户演示
- [ ] 接入真实 BMS 数据流（CAN 总线 / Modbus / MQTT）
- [ ] 支持更多电池型号的模型微调
- [ ] 增加批量预测接口
- [ ] 增加模型版本管理

## License

Private / Commercial
