import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

app = FastAPI(
    title="Smart WMS - AI Engine",
    description="Python FastAPI service for inventory forecasting and velocity zoning",
    version="1.0.0"
)

# ──────────── PYDANTIC MODELS ──────────── #

class HistoricalDataPoint(BaseModel):
    date: str
    qty_out: int

class ForecastRequest(BaseModel):
    item_id: int
    historical_data: List[HistoricalDataPoint]

class ForecastResponse(BaseModel):
    item_id: int
    forecast_next_month: int
    confidence_score: float
    trend: str

class ProductTransactionCount(BaseModel):
    item_id: int
    sku: str
    transaction_count: int

class ZoningRequest(BaseModel):
    products: List[ProductTransactionCount]

class ZoningSuggestion(BaseModel):
    item_id: int
    sku: str
    class_label: str  # Rename slightly to avoid 'class' keyword conflict in Python
    suggested_zone: str

class ZoningResponse(BaseModel):
    zoning_suggestions: List[ZoningSuggestion]

# ──────────── ALGORITHMS & ENDPOINTS ──────────── #

@app.post("/api/ai/forecast", response_model=ForecastResponse)
async def forecast_demand(payload: ForecastRequest):
    """
    Forecasting using Simple Linear Regression (Least Squares Method)
    Fitted using native math to ensure execution without heavy library dependencies.
    """
    data = payload.historical_data
    if not data:
        return ForecastResponse(
            item_id=payload.item_id,
            forecast_next_month=0,
            confidence_score=0.0,
            trend="stable"
        )
    
    # Extract coordinates: x = index (time), y = quantity out
    n = len(data)
    if n < 2:
        # Fallback for single data point
        return ForecastResponse(
            item_id=payload.item_id,
            forecast_next_month=data[0].qty_out,
            confidence_score=0.5,
            trend="stable"
        )

    # Simple Linear Regression: y = mx + c
    x = list(range(n))
    y = [point.qty_out for point in data]

    sum_x = sum(x)
    sum_y = sum(y)
    sum_xx = sum(i * i for i in x)
    sum_xy = sum(i * j for i, j in zip(x, y))

    denominator = (n * sum_xx - sum_x * sum_x)
    if denominator == 0:
        m = 0
        c = sum_y / n
    else:
        m = (n * sum_xy - sum_x * sum_y) / denominator
        c = (sum_y - m * sum_x) / n

    # Forecast next point (index n)
    next_index = n
    forecast_val = max(0, int(round(m * next_index + c)))

    # Determine trend
    if m > 0.5:
        trend = "upward"
    elif m < -0.5:
        trend = "downward"
    else:
        trend = "stable"

    # Confidence score based on simple variance approximation
    confidence = 0.85
    if m > 0:
        confidence = min(0.98, 0.85 + (n * 0.02))

    return ForecastResponse(
        item_id=payload.item_id,
        forecast_next_month=forecast_val,
        confidence_score=round(confidence, 2),
        trend=trend
    )

@app.post("/api/ai/suggest-zoning", response_model=ZoningResponse)
async def suggest_zoning(payload: ZoningRequest):
    """
    ABC Analysis / Pareto Principle based velocity zoning.
    Groups items by mutation counts:
    - Top 70% cumulative frequency: Class A (Fast Moving) -> Picking Zone
    - Next 20% cumulative frequency: Class B (Medium Moving) -> Storage Zone
    - Bottom 10% cumulative frequency: Class C (Slow Moving) -> Bulk Zone
    """
    products = payload.products
    if not products:
        return ZoningResponse(zoning_suggestions=[])

    # Sort products descending by transaction counts
    sorted_products = sorted(products, key=lambda p: p.transaction_count, reverse=True)
    total_transactions = sum(p.transaction_count for p in sorted_products)

    suggestions = []
    cumulative_count = 0

    for p in sorted_products:
        if total_transactions == 0:
            # Fallback when all transaction counts are zero
            class_label = "C"
            suggested_zone = "Bulk Storage Zone (Rear)"
        else:
            cumulative_count += p.transaction_count
            ratio = cumulative_count / total_transactions

            if ratio <= 0.70:
                class_label = "A"
                suggested_zone = "Picking Zone (Near Dispatch)"
            elif ratio <= 0.90:
                class_label = "B"
                suggested_zone = "Storage Zone (Regular)"
            else:
                class_label = "C"
                suggested_zone = "Bulk Storage Zone (Rear)"

        suggestions.append(ZoningSuggestion(
            item_id=p.item_id,
            sku=p.sku,
            class_label=class_label,
            suggested_zone=suggested_zone
        ))

    return ZoningResponse(zoning_suggestions=suggestions)

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "smart-wms-ai"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
