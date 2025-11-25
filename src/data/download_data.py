import pandas as pd
import os

# URL du dataset
url = "https://raw.githubusercontent.com/Himanshu-1703/reddit-sentiment-analysis/refs/heads/main/data/reddit.csv"

# Télécharger
print("Téléchargement du dataset ...")
df = pd.read_csv(url)

# Créer le dossier si inexistant
os.makedirs("data/raw", exist_ok=True)

# Sauvegarder
df.to_csv("data/raw/reddit.csv", index=False)

print(f" Dataset téléchargé : {len(df)} commentaires")
print(f"\nDistribution des labels :")
print(df['category'].value_counts())
print(f"\nAperçu des données :")
print(df.head())