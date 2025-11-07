import torch
import json
import pickle
import os
import yaml
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

def load_params():
    with open('params.yaml', 'r') as f:
        return yaml.safe_load(f)

def evaluate_model():
    print("📊 Évaluation du modèle...")
    params = load_params()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Chargement du modèle
    from train import DigitClassifier
    model = DigitClassifier()
    model.load_state_dict(torch.load('models/digit_classifier.pth', map_location=device))
    model.to(device)
    model.eval()
    
    # Chargement des données de test
    with open('data/processed/test_loader.pkl', 'rb') as f:
        test_loader = pickle.load(f)
    
    # Évaluation
    all_preds = []
    all_targets = []
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            correct += (pred == target).sum().item()
            total += target.size(0)
    
    test_accuracy = correct / total
    
    # Métriques
    report = classification_report(all_targets, all_preds, output_dict=True)
    cm = confusion_matrix(all_targets, all_preds)
    
    test_metrics = {
        'test_accuracy': float(test_accuracy),
        'per_class_accuracy': report['accuracy'],
        'macro_avg': report['macro avg'],
        'weighted_avg': report['weighted avg'],
        'confusion_matrix': cm.tolist()
    }
    
    # Sauvegarde
    os.makedirs('metrics', exist_ok=True)
    with open('metrics/test_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    # Rapport détaillé
    class_report_df = pd.DataFrame(report).transpose()
    class_report_df.to_csv('metrics/detailed_classification_report.csv')
    
    print(f"✅ Évaluation terminée - Accuracy: {test_accuracy:.4f}")
    return test_metrics

if __name__ == "__main__":
    evaluate_model()