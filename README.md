# Multi-Modal Anomaly Detection Engine

> Real-time distributed anomaly detection by **Vamshi Krishna Janagama**

## Architecture
```
Data Stream
    ↓
┌─────────────────────────────────┐
│  Multi-Modal Ensemble           │
│  ├── IsolationForest  (50%)     │
│  ├── LocalOutlierFactor (30%)   │
│  └── Statistical Z+IQR  (20%)  │
└─────────────────────────────────┘
    ↓
Anomaly Score [0,1] → Threshold=0.85
    ↓
REST API / WebSocket Stream → Alerts
```

## Key Results
| Metric | Value |
|--------|-------|
| Detection Rate | **95%+** |
| False Positive Rate | < 3% |
| Latency (1K records) | ~12ms |
| PySpark vs Pandas speedup | **4×** |

## Quick Start
```bash
pip install -r requirements.txt
uvicorn src.api.server:app --reload --port 8001

# Fit on reference data
curl -X POST http://localhost:8001/fit \
  -d '{"data": [[1.2, 0.5, ...], ...]}'

# Stream detection via WebSocket
wscat -c ws://localhost:8001/ws/stream
```

## Run Tests
```bash
pytest tests/ -v --tb=short
```

## Tech Stack
`scikit-learn` · `FastAPI` · `WebSockets` · `PySpark` · `scipy` · `numpy`
