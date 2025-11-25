import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import joblib
import time
import os

print("=" * 60)
print("ENTRAÎNEMENT DU MODÈLE DE SENTIMENT")
print("=" * 60)

# 1. Charger les données
print("\n1. Chargement des données...")
train_df = pd.read_csv("data/processed/train.csv")
test_df = pd.read_csv("data/processed/test.csv")

X_train = train_df['text']
y_train = train_df['label']
X_test = test_df['text']
y_test = test_df['label']

print(f"✓ Train: {len(X_train)} | Test: {len(X_test)}")

# 2. Vectorisation TF-IDF
print("\n2. Vectorisation TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=5000,      # Top 5000 mots les plus importants
    ngram_range=(1, 2),     # Unigrammes et bigrammes
    min_df=2,               # Ignore les mots qui apparaissent < 2 fois
    max_df=0.8,             # Ignore les mots trop fréquents (>80%)
    strip_accents='unicode',
    lowercase=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"✓ Vocabulaire: {len(vectorizer.get_feature_names_out())} mots")
print(f"✓ Shape train: {X_train_tfidf.shape}")

# 3. Entraînement Logistic Regression
print("\n3. Entraînement Logistic Regression...")
start_time = time.time()

lr_model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    class_weight='balanced',  # Gère le déséquilibre des classes
    random_state=42,
    solver='lbfgs'
)

lr_model.fit(X_train_tfidf, y_train)
train_time = time.time() - start_time

print(f"✓ Entraînement terminé en {train_time:.2f}s")

# 4. Évaluation
print("\n4. ÉVALUATION SUR LE TEST SET")
print("-" * 60)

y_pred = lr_model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"F1-Score (weighted): {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, 
                          target_names=['Négatif (-1)', 'Neutre (0)', 'Positif (1)']))

print("\nMatrice de Confusion:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# 5. Test de vitesse d'inférence
print("\n5. TEST DE PERFORMANCE")
print("-" * 60)

test_batch = X_test[:50]
test_batch_tfidf = vectorizer.transform(test_batch)

start = time.time()
predictions = lr_model.predict(test_batch_tfidf)
inference_time = (time.time() - start) * 1000  # en ms

print(f"Temps d'inférence pour 50 commentaires: {inference_time:.2f}ms")
print(f"Temps moyen par commentaire: {inference_time/50:.2f}ms")

# 6. Sauvegarder le modèle
print("\n6. Sauvegarde du modèle...")
os.makedirs("models", exist_ok=True)

joblib.dump(lr_model, "models/sentiment_model.joblib")
joblib.dump(vectorizer, "models/vectorizer.joblib")

print("✓ Modèle sauvegardé: models/sentiment_model.joblib")
print("✓ Vectorizer sauvegardé: models/vectorizer.joblib")

# 7. Résumé final
print("\n" + "=" * 60)
print("RÉSUMÉ")
print("=" * 60)
print(f"✓ Accuracy: {accuracy*100:.2f}%")
print(f"✓ F1-Score: {f1:.4f}")
print(f"✓ Temps d'inférence: {inference_time:.2f}ms pour 50 commentaires")
print(f"✓ Objectif atteint: {'OUI' if accuracy >= 0.80 and f1 > 0.75 else 'NON'}")