from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from app.pipeline_loader import ModelPredictor
from app.schemas import (
    BatchHouseFeatureInput,
    BatchPredictionOutput,
    HouseFeatureInput,
    PredictionOutput,
)

# Bien toan cuc giu instance predictor trong suot vong doi ung dung
predictor: ModelPredictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    artifact_path = os.getenv(
        "MODEL_PATH", "artifacts/rent_model_pipeline.joblib"
    )

    if not os.path.exists(artifact_path):
        raise FileNotFoundError(
            f"[ERROR] Khong tim thay artifact tai: {artifact_path}. Vui long chay 'python train.py' truoc."
        )

    print(f"[INFO] Dang load model tu {artifact_path} vao RAM...")
    predictor = ModelPredictor(artifact_path)
    print(f"[SUCCESS] Load model thanh cong: {predictor.model_name}")

    yield

    print("[INFO] Don dep ung dung truoc khi tat server...")


app = FastAPI(
    title="House Rent Prediction API",
    description="REST API du doan gia thue nha su dung Scikit-learn Pipeline, FastAPI va Docker.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    """Chuyen huong trang chu sang Swagger UI documentation."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Health"])
def health_check():
    """Kiem tra trang thai hoat dong cua API va model da san sang chua."""
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Model chua duoc load vao bo nho."
        )
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": predictor.model_name,
        "metrics": predictor.metrics,
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Inference"])
def predict_single(input_data: HouseFeatureInput):
    """Du doan gia thue cho 1 can nha."""
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Model chua san sang de du doan."
        )
    try:
        results = predictor.predict([input_data])
        return PredictionOutput(
            predicted_rent=results[0],
            currency="INR",
            model_used=predictor.model_name,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Loi du doan: {str(e)}")


@app.post(
    "/predict/batch", response_model=BatchPredictionOutput, tags=["Inference"]
)
def predict_batch(batch_data: BatchHouseFeatureInput):
    """Du doan gia thue cho danh sach nhieu can nha cung luc."""
    if predictor is None:
        raise HTTPException(
            status_code=503, detail="Model chua san sang de du doan."
        )
    try:
        results = predictor.predict(batch_data.houses)
        outputs = [
            PredictionOutput(
                predicted_rent=val,
                currency="INR",
                model_used=predictor.model_name,
            )
            for val in results
        ]
        return BatchPredictionOutput(total=len(outputs), predictions=outputs)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Loi du doan batch: {str(e)}"
        )

