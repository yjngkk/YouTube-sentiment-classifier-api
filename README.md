---
title: YouTube Sentiment Analysis API
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
---

# YouTube Sentiment Analysis API

API REST pour analyser le sentiment des commentaires YouTube en temps réel.

## Endpoints

### GET /health

Vérifier l'état de l'API

### POST /predict_batch

Analyser un batch de commentaires

**Request:**

```json
{
  "comments": ["This is amazing!", "I hate this", "It's okay"]
}
```

**Response:**

```json
{
  "predictions": [...],
  "statistics": {
    "total_comments": 3,
    "positive": 1,
    "neutral": 1,
    "negative": 1
  },
  "processing_time_ms": 15.2
}
```

## Utilisation

Utilisez l'extension Chrome pour analyser automatiquement les commentaires YouTube.

Développé par [Ton Nom] - ENSAM Rabat
