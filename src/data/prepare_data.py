import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# Charger les données nettoyées
df = pd.read_csv("data/processed/cleaned_data.csv")



# 1. Distribution des classes
print("\n1. Distribution des labels :")
print(df['label'].value_counts())
print(f"\nPourcentages :")
print(df['label'].value_counts(normalize=True) * 100)

# 2. Longueur des textes par classe
print("\n2. Longueur moyenne par sentiment :")
df['text_length'] = df['text'].str.len()
print(df.groupby('label')['text_length'].mean())


print("\n3. Création du split train/test...")
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y  # Garde les mêmes proportions
)

print(f"Train set : {len(X_train)} commentaires")
print(f"Test set : {len(X_test)} commentaires")

print("\nDistribution train :")
print(y_train.value_counts())

print("\nDistribution test :")
print(y_test.value_counts())

# Sauvegarder les splits
train_df = pd.DataFrame({'text': X_train, 'label': y_train})
test_df = pd.DataFrame({'text': X_test, 'label': y_test})

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("\n✓ Fichiers sauvegardés :")
print("  - data/processed/train.csv")
print("  - data/processed/test.csv")

# Visualisation (optionnel, pour le rapport)
os.makedirs("logs", exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Distribution des labels
df['label'].value_counts().plot(kind='bar', ax=axes[0], color=['red', 'gray', 'green'])
axes[0].set_title('Distribution des sentiments')
axes[0].set_xlabel('Sentiment')
axes[0].set_ylabel('Nombre de commentaires')
axes[0].set_xticklabels(['Négatif (-1)', 'Neutre (0)', 'Positif (1)'], rotation=0)

# Longueur des textes
df.boxplot(column='text_length', by='label', ax=axes[1])
axes[1].set_title('Longueur des textes par sentiment')
axes[1].set_xlabel('Sentiment')
axes[1].set_ylabel('Longueur (caractères)')

plt.tight_layout()
plt.savefig("logs/data_exploration.png", dpi=150)
print("\n✓ Graphique sauvegardé : logs/data_exploration.png")