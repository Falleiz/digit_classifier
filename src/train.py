import torch
import torch.nn as nn
import torch.optim as optim
import pickle
import json
import os
import yaml

class DigitClassifier(nn.Module):
    def __init__(self, hidden_size=128, dropout=0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size//2, 10)
        )
    
    def forward(self, x):
        return self.network(x)

def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

def train_model():
    print("Début de l'entraînement...")
    params = load_params()
    train_params = params['train']
    
    # Chargement des données
    with open('data/processed/train_loader.pkl', 'rb') as f:
        train_loader = pickle.load(f)
    with open('data/processed/val_loader.pkl', 'rb') as f:
        val_loader = pickle.load(f)
    
    # Device (CPU sur Windows souvent)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📱 Utilisation de: {device}")
    
    model = DigitClassifier(
        hidden_size=train_params['hidden_size'],
        dropout=train_params['dropout']
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=train_params['learning_rate'])
    
    # Entraînement
    best_val_acc = 0
    training_metrics = {
        'train_loss': [],
        'val_accuracy': [],
        'best_epoch': 0,
        'final_val_accuracy': 0
    }
    
    for epoch in range(train_params['epochs']):
        # Training
        model.train()
        train_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                val_correct += (pred == target).sum().item()
                val_total += target.size(0)
        
        val_acc = val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        
        training_metrics['train_loss'].append(float(avg_train_loss))
        training_metrics['val_accuracy'].append(float(val_acc))
        
        print(f'Epoch {epoch+1}/{train_params["epochs"]}, '
              f'Loss: {avg_train_loss:.4f}, Val Acc: {val_acc:.4f}')
        
        # Sauvegarde du meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            training_metrics['best_epoch'] = epoch + 1
            training_metrics['final_val_accuracy'] = float(val_acc)
            os.makedirs('models', exist_ok=True)
            torch.save(model.state_dict(), 'models/digit_classifier.pth')
    
    # Sauvegarde des métriques
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/training_metrics.json', 'w') as f:
        json.dump(training_metrics, f, indent=2)
    
    print(f"✅ Entraînement terminé! Meilleure accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train_model()