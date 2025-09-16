"""
Wine Quality Prediction API

FastAPI application for serving wine quality prediction models
with monitoring, health checks, and batch processing capabilities.
"""

import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional
import yaml
import json
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import traceback

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import uvicorn

# Add project root to path for imports
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

# Now we can import the preprocessor
try:
    from ml.preprocessor import WineQualityPreprocessor
except ModuleNotFoundError:
    # Fallback: try direct import if ml module not found
    sys.path.insert(0, str(project_root / "ml"))
    from preprocessor import WineQualityPreprocessor


# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global variables for model and preprocessor
model = None
preprocessor = None
model_info = None
config = None


# Pydantic models for request/response validation
class WineFeatures(BaseModel):
    """Wine chemical properties for quality prediction."""

    fixed_acidity: float = Field(..., description="Fixed acidity level", ge=0, le=20)
    volatile_acidity: float = Field(
        ..., description="Volatile acidity level", ge=0, le=2
    )
    citric_acid: float = Field(..., description="Citric acid content", ge=0, le=2)
    residual_sugar: float = Field(
        ..., description="Residual sugar content", ge=0, le=20
    )
    chlorides: float = Field(..., description="Chlorides content", ge=0, le=1)
    free_sulfur_dioxide: float = Field(
        ..., description="Free sulfur dioxide", ge=0, le=100
    )
    total_sulfur_dioxide: float = Field(
        ..., description="Total sulfur dioxide", ge=0, le=300
    )
    density: float = Field(..., description="Wine density", ge=0.98, le=1.05)
    pH: float = Field(..., description="pH level", ge=2.0, le=5.0)
    sulphates: float = Field(..., description="Sulphates content", ge=0, le=3)
    alcohol: float = Field(..., description="Alcohol percentage", ge=7, le=17)

    @validator("*", pre=True)
    def validate_numeric(cls, v):
        """Ensure all values are numeric and not NaN."""
        if pd.isna(v) or np.isinf(v):
            raise ValueError("Value cannot be NaN or infinite")
        return float(v)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to DataFrame with proper column names."""
        data = {
            "fixed acidity": [self.fixed_acidity],
            "volatile acidity": [self.volatile_acidity],
            "citric acid": [self.citric_acid],
            "residual sugar": [self.residual_sugar],
            "chlorides": [self.chlorides],
            "free sulfur dioxide": [self.free_sulfur_dioxide],
            "total sulfur dioxide": [self.total_sulfur_dioxide],
            "density": [self.density],
            "pH": [self.pH],
            "sulphates": [self.sulphates],
            "alcohol": [self.alcohol],
        }
        return pd.DataFrame(data)


class WineQualityPrediction(BaseModel):
    """Wine quality prediction response."""

    predicted_quality: int = Field(
        ..., description="Predicted wine quality (3-8 scale)"
    )
    predicted_quality_label: str = Field(..., description="Quality description")
    prediction_confidence: float = Field(..., description="Model confidence (0-1)")
    confidence_level: str = Field(..., description="Confidence level category")
    quality_probabilities: Dict[str, float] = Field(
        ..., description="Probability for each quality class"
    )
    model_info: Dict[str, str] = Field(..., description="Model metadata")
    timestamp: str = Field(..., description="Prediction timestamp")


class BatchWineRequest(BaseModel):
    """Batch wine quality prediction request."""

    wines: List[WineFeatures] = Field(..., description="List of wine samples")
    include_details: bool = Field(
        default=True, description="Include detailed probabilities"
    )

    @validator("wines")
    def validate_batch_size(cls, v):
        """Validate batch size."""
        if len(v) == 0:
            raise ValueError("Batch cannot be empty")
        if len(v) > 1000:
            raise ValueError("Batch size cannot exceed 1000 samples")
        return v


class BatchWineResponse(BaseModel):
    """Batch wine quality prediction response."""

    predictions: List[WineQualityPrediction] = Field(
        ..., description="Individual predictions"
    )
    summary: Dict[str, any] = Field(..., description="Batch summary statistics")
    processing_time_seconds: float = Field(..., description="Total processing time")


class HealthResponse(BaseModel):
    """API health check response."""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    preprocessor_loaded: bool = Field(..., description="Whether preprocessor is loaded")
    model_info: Optional[Dict] = Field(None, description="Model metadata")
    api_version: str = Field(..., description="API version")
    uptime_seconds: float = Field(..., description="Service uptime")


# FastAPI app initialization
app = FastAPI(
    title="Wine Quality Prediction API",
    description="ML-powered API for predicting wine quality using chemical properties",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Service start time for uptime calculation
start_time = datetime.now()


def load_configuration():
    """Load configuration from YAML file."""
    global config

    config_path = Path("ml/config.yaml")
    if not config_path.exists():
        logger.error(f"Configuration file not found: {config_path}")
        return False

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        logger.info("Configuration loaded successfully")
        return True
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return False


def load_model_artifacts():
    """Load trained model and preprocessor."""
    global model, preprocessor, model_info

    try:
        # Load model
        model_path = Path("data/processed/best_model.pkl")
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            return False

        model = joblib.load(model_path)
        logger.info(f"Loaded model: {type(model).__name__}")

        # Load preprocessor
        preprocessor_path = Path("data/processed/preprocessor.pkl")
        if not preprocessor_path.exists():
            logger.error(f"Preprocessor not found: {preprocessor_path}")
            return False

        preprocessor = WineQualityPreprocessor.load(str(preprocessor_path))
        logger.info("Loaded preprocessor")

        # Load model info
        info_path = Path("data/processed/best_model_info.json")
        if info_path.exists():
            with open(info_path, "r") as f:
                model_info = json.load(f)
            logger.info(f"Loaded model info: {model_info.get('model_name', 'unknown')}")
        else:
            model_info = {
                "model_name": "unknown",
                "model_type": type(model).__name__,
                "loading_time": datetime.now().isoformat(),
            }

        return True

    except Exception as e:
        logger.error(f"Failed to load model artifacts: {e}")
        return False


def get_model_dependencies():
    """Dependency to ensure model is loaded."""
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=503, detail="Model not loaded. Please check service health."
        )
    return model, preprocessor


def predict_wine_quality(wine_data: pd.DataFrame) -> Dict:
    """Make wine quality prediction for given data."""
    global config

    try:
        # Preprocess data
        X_processed = preprocessor.transform(wine_data)

        # Make prediction
        prediction = model.predict(X_processed)[0]
        prediction_proba = model.predict_proba(X_processed)[0]

        # Get class labels
        classes = model.classes_

        # Create result
        result = {
            "predicted_quality": int(prediction),
            "predicted_quality_label": config["domain"]["quality_labels"].get(
                prediction, f"Quality {prediction}"
            ),
            "prediction_confidence": float(np.max(prediction_proba)),
            "confidence_level": get_confidence_level(np.max(prediction_proba)),
            "quality_probabilities": {
                str(class_label): float(prob)
                for class_label, prob in zip(classes, prediction_proba)
            },
            "model_info": {
                "model_name": model_info.get("model_name", "unknown"),
                "model_type": model_info.get("model_type", type(model).__name__),
            },
            "timestamp": datetime.now().isoformat(),
        }

        return result

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


def get_confidence_level(confidence: float) -> str:
    """Convert confidence score to level."""
    if confidence >= 0.8:
        return "Very High"
    elif confidence >= 0.6:
        return "High"
    elif confidence >= 0.4:
        return "Medium"
    else:
        return "Low"


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    logger.info("Starting Wine Quality Prediction API...")

    # Load configuration
    if not load_configuration():
        logger.error("Failed to load configuration")
        sys.exit(1)

    # Load model artifacts
    if not load_model_artifacts():
        logger.error("Failed to load model artifacts")
        sys.exit(1)

    logger.info("✅ Wine Quality Prediction API started successfully")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with basic API information."""
    return {
        "service": "Wine Quality Prediction API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Comprehensive health check endpoint."""
    uptime = (datetime.now() - start_time).total_seconds()

    return HealthResponse(
        status=(
            "healthy" if model is not None and preprocessor is not None else "unhealthy"
        ),
        model_loaded=model is not None,
        preprocessor_loaded=preprocessor is not None,
        model_info=model_info,
        api_version="1.0.0",
        uptime_seconds=uptime,
    )


@app.get("/model/info")
async def get_model_info():
    """Get detailed model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    info = {
        "model_metadata": model_info,
        "model_type": type(model).__name__,
        "feature_count": (
            len(preprocessor.get_feature_names_out()) if preprocessor else 0
        ),
        "input_features": preprocessor.feature_names_in_ if preprocessor else [],
        "output_features": preprocessor.get_feature_names_out() if preprocessor else [],
        "quality_classes": (
            model.classes_.tolist() if hasattr(model, "classes_") else []
        ),
        "quality_labels": config["domain"]["quality_labels"] if config else {},
    }

    return info


@app.post("/predict", response_model=WineQualityPrediction)
async def predict_single_wine(
    wine: WineFeatures, dependencies=Depends(get_model_dependencies)
):
    """Predict quality for a single wine sample."""
    try:
        # Convert to DataFrame
        wine_df = wine.to_dataframe()

        # Make prediction
        result = predict_wine_quality(wine_df)

        return WineQualityPrediction(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Single prediction failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchWineResponse)
async def predict_batch_wines(
    request: BatchWineRequest,
    background_tasks: BackgroundTasks,
    dependencies=Depends(get_model_dependencies),
):
    """Predict quality for multiple wine samples."""
    start_time_batch = datetime.now()

    try:
        predictions = []

        # Process each wine sample
        for wine in request.wines:
            wine_df = wine.to_dataframe()
            result = predict_wine_quality(wine_df)

            # Include full details or simplified response
            if request.include_details:
                predictions.append(WineQualityPrediction(**result))
            else:
                # Simplified response for large batches
                simplified = {
                    "predicted_quality": result["predicted_quality"],
                    "predicted_quality_label": result["predicted_quality_label"],
                    "prediction_confidence": result["prediction_confidence"],
                    "confidence_level": result["confidence_level"],
                    "quality_probabilities": {},
                    "model_info": result["model_info"],
                    "timestamp": result["timestamp"],
                }
                predictions.append(WineQualityPrediction(**simplified))

        # Calculate batch statistics
        processing_time = (datetime.now() - start_time_batch).total_seconds()

        # Generate summary
        quality_counts = {}
        confidence_sum = 0

        for pred in predictions:
            quality = pred.predicted_quality
            quality_counts[quality] = quality_counts.get(quality, 0) + 1
            confidence_sum += pred.prediction_confidence

        summary = {
            "total_samples": len(predictions),
            "average_confidence": confidence_sum / len(predictions),
            "quality_distribution": quality_counts,
            "processing_time_seconds": processing_time,
            "samples_per_second": (
                len(predictions) / processing_time if processing_time > 0 else 0
            ),
        }

        # Log batch processing in background
        background_tasks.add_task(
            log_batch_prediction, len(predictions), processing_time
        )

        return BatchWineResponse(
            predictions=predictions,
            summary=summary,
            processing_time_seconds=processing_time,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500, detail=f"Batch prediction failed: {str(e)}"
        )


@app.post("/model/reload")
async def reload_model():
    """Reload model and preprocessor from disk."""
    try:
        success = load_model_artifacts()
        if success:
            return {"status": "success", "message": "Model reloaded successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to reload model")
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Model reload failed: {str(e)}")


@app.get("/metrics")
async def get_metrics():
    """Get basic API metrics."""
    uptime = (datetime.now() - start_time).total_seconds()

    metrics = {
        "uptime_seconds": uptime,
        "uptime_hours": uptime / 3600,
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "service_status": (
            "healthy" if model is not None and preprocessor is not None else "unhealthy"
        ),
        "api_version": "1.0.0",
    }

    return metrics


def log_batch_prediction(sample_count: int, processing_time: float):
    """Background task to log batch prediction metrics."""
    logger.info(
        f"Batch prediction completed: {sample_count} samples in {processing_time:.2f}s"
    )


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return {
        "error": exc.detail,
        "status_code": exc.status_code,
        "timestamp": datetime.now().isoformat(),
    }


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    logger.error(traceback.format_exc())
    return {
        "error": "Internal server error",
        "status_code": 500,
        "timestamp": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    # Configuration
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    reload = os.getenv("API_RELOAD", "false").lower() == "true"

    logger.info(f"Starting Wine Quality API on {host}:{port}")

    uvicorn.run("api.main:app", host=host, port=port, reload=reload, log_level="info")
