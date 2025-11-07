import torch
from torch.utils.data import DataLoader, random_split
import pickle
import yaml
import os

def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

def preprocess_data():
    print("🔧 Preprocessing des données...")
    params = load_params()
    prep_params = params['prepare']
    
    # Chargement des données
    from torchvision import datasets, transforms
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Chargement depuis le stockage local
    train_data = datasets.MNIST(
        root='data/raw', 
        train=True, 
        download=False, 
        transform=transform
    )
    
    test_data = datasets.MNIST(
        root='data/raw', 
        train=False, 
        download=False, 
        transform=transform
    )
    
    # Split train/validation
    train_size = int(prep_params['train_ratio'] * len(train_data))
    val_size = len(train_data) - train_size
    
    train_dataset, val_dataset = random_split(
        train_data, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(prep_params['random_seed'])
    )
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    
    # Sauvegarde
    os.makedirs('data/processed', exist_ok=True)
    
    with open('data/processed/train_loader.pkl', 'wb') as f:
        pickle.dump(train_loader, f)
    with open('data/processed/val_loader.pkl', 'wb') as f:
        pickle.dump(val_loader, f)
    with open('data/processed/test_loader.pkl', 'wb') as f:
        pickle.dump(test_loader, f)
    
    print(f"✅ Preprocessing terminé: {len(train_dataset)} train, {len(val_dataset)} val, {len(test_data)} test")

if __name__ == "__main__":
    preprocess_data()