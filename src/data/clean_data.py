import pandas as pd
import re
import os

print("Chargement des données...")
df = pd.read_csv("data/raw/reddit.csv")

print(f"Avant nettoyage : {len(df)} commentaires")

# Fonction de nettoyage
def clean_text(text):
    if pd.isna(text):
        return ""
    
    # Convertir en minuscules
    text = text.lower()
    
    # Supprimer URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Supprimer mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Supprimer hashtags mais garder le texte
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Supprimer caractères spéciaux (garder lettres, chiffres, espaces)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # Supprimer espaces multiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Appliquer le nettoyage
print("Nettoyage en cours...")
df['clean_comment'] = df['clean_comment'].apply(clean_text)

# Supprimer les commentaires vides ou trop courts
df = df[df['clean_comment'].str.len() > 5]

# Renommer les colonnes
df = df.rename(columns={'clean_comment': 'text', 'category': 'label'})
df = df[['text', 'label']]

print(f"Après nettoyage : {len(df)} commentaires")
print(f"\nDistribution finale :")
print(df['label'].value_counts())

# Statistiques sur la longueur des textes
print(f"\nLongueur moyenne : {df['text'].str.len().mean():.1f} caractères")
print(f"Longueur min : {df['text'].str.len().min()}")
print(f"Longueur max : {df['text'].str.len().max()}")

# Sauvegarder
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/cleaned_data.csv", index=False)

print("\n✓ Données nettoyées sauvegardées dans data/processed/cleaned_data.csv")