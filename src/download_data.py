import torch
from torchvision import datasets, transforms
import pandas as pd
import os

def download_mnist():
    """Télécharge le dataset MNIST"""
    print("📥 Téléchargement des données MNIST...")
    
    transform = transforms.ToTensor()
    
    # Téléchargement des données
    train_data = datasets.MNIST(
        root='data/raw', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_data = datasets.MNIST(
        root='data/raw', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    # Création du dossier si nécessaire
    os.makedirs('data/raw', exist_ok=True)
    
    # Métadonnées
    metadata = {
        'train_samples': len(train_data),
        'test_samples': len(test_data),
        'classes': 10,
        'image_shape': (1, 28, 28)
    }
    
    pd.DataFrame([metadata]).to_csv('data/raw/metadata.csv', index=False)
    print(f"✅ Données téléchargées : {len(train_data)} train, {len(test_data)} test")

if __name__ == "__main__":
    download_mnist()