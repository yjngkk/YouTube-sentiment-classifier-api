from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import joblib
import numpy as np
from datetime import datetime
import os

# Charger le modèle et le vectorizer
MODEL_PATH = "models/sentiment_model.joblib"
VECTORIZER_PATH = "models/vectorizer.joblib"

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    print("✓ Modèle chargé avec succès")
except Exception as e:
    print(f"❌ Erreur chargement modèle: {e}")
    model = None
    vectorizer = None

# Initialiser FastAPI
app = FastAPI(
    title="YouTube Sentiment Analysis API",
    description="API pour analyser le sentiment des commentaires YouTube",
    version="1.0.0"
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modèles Pydantic
class BatchRequest(BaseModel):
    comments: List[str] = Field(..., min_length=1, description="Liste de commentaires")

class PredictionResponse(BaseModel):
    text: str
    sentiment: int
    sentiment_label: str
    confidence: float

class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    statistics: dict
    processing_time_ms: float

# Mapping des labels
SENTIMENT_MAP = {
    -1: "Négatif",
    0: "Neutre",
    1: "Positif"
}

# Routes
@app.get("/")
def root():
    return {
        "message": "YouTube Sentiment Analysis API",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "predict_batch": "/predict_batch"
        }
    }

@app.get("/health")
def health_check():
    """Vérifie l'état de l'API et du modèle"""
    model_loaded = model is not None and vectorizer is not None
    
    return {
        "status": "healthy" if model_loaded else "unhealthy",
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    """Analyse un batch de commentaires"""
    
    if model is None or vectorizer is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    
    start_time = datetime.now()
    
    try:
        # Vectorisation
        X = vectorizer.transform(request.comments)
        
        # Prédictions
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Construire les résultats
        results = []
        for i, (text, pred, proba) in enumerate(zip(request.comments, predictions, probabilities)):
            confidence = float(np.max(proba))
            
            results.append(PredictionResponse(
                text=text[:100] + "..." if len(text) > 100 else text,
                sentiment=int(pred),
                sentiment_label=SENTIMENT_MAP[int(pred)],
                confidence=round(confidence, 4)
            ))
        
        # Statistiques
        unique, counts = np.unique(predictions, return_counts=True)
        sentiment_counts = dict(zip([int(x) for x in unique], [int(x) for x in counts]))
        
        total = len(predictions)
        stats = {
            "total_comments": total,
            "positive": sentiment_counts.get(1, 0),
            "neutral": sentiment_counts.get(0, 0),
            "negative": sentiment_counts.get(-1, 0),
            "positive_percent": round(sentiment_counts.get(1, 0) / total * 100, 2),
            "neutral_percent": round(sentiment_counts.get(0, 0) / total * 100, 2),
            "negative_percent": round(sentiment_counts.get(-1, 0) / total * 100, 2),
        }
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return BatchResponse(
            predictions=results,
            statistics=stats,
            processing_time_ms=round(processing_time, 2)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction: {str(e)}")