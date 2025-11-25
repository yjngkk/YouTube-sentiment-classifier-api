# Image de base légère
FROM python:3.10-slim

# Répertoire de travail
WORKDIR /app

# Copier requirements en premier (cache Docker)
COPY requirements.txt .

# Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier les fichiers nécessaires
COPY app_api.py .
COPY models/ ./models/

# Exposer le port 7860 (standard Hugging Face)
EXPOSE 7860

# Variables d'environnement
ENV PYTHONUNBUFFERED=1

# Commande de démarrage
CMD ["uvicorn", "app_api:app", "--host", "0.0.0.0", "--port", "7860"]