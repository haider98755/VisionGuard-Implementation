"""
Training Script for YOLOv8 Weapon Detection
"""

from ultralytics import YOLO
import torch
from pathlib import Path
import yaml

class YOLOv8WeaponTrainer:
    def __init__(self, data_yaml, model_name='yolov8n.pt', project_dir='models/yolov8_weapon'):
        self.data_yaml = data_yaml
        self.model_name = model_name
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        
    def train(self, epochs=30, batch_size=16, img_size=416, lr=0.001):
        """
        Train YOLOv8 for weapon detection
        """
        # Load pretrained YOLO model
        model = YOLO(self.model_name)  # Pre-trained on COCO
        
        # Train the model
        results = model.train(
            data=self.data_yaml,
            epochs=epochs,
            batch=batch_size,
            imgsz=img_size,
            lr0=lr,
            optimizer='Adam',
            device=0 if torch.cuda.is_available() else 'cpu',
            project=str(self.project_dir),
            name='weapon_detection',
            exist_ok=True,
            pretrained=True,
            verbose=True,
            # Additional settings
            patience=10,  # Early stopping patience
            save=True,
            save_period=5,  # Save checkpoint every 5 epochs
            cache=False,
            workers=8,
            plots=True
        )
        
        return results
    
    def validate(self, weights_path):
        """
        Validate trained model
        """
        model = YOLO(weights_path)
        
        results = model.val(
            data=self.data_yaml,
            device=0 if torch.cuda.is_available() else 'cpu',
            plots=True
        )
        
        return results
    
    def export_metrics(self, results):
        """
        Export training metrics
        """
        metrics = {
            'mAP50': results.results_dict.get('metrics/mAP50(B)', 0),
            'mAP50-95': results.results_dict.get('metrics/mAP50-95(B)', 0),
            'precision': results.results_dict.get('metrics/precision(B)', 0),
            'recall': results.results_dict.get('metrics/recall(B)', 0)
        }
        
        print("\n=== YOLOv8 Weapon Detection Metrics ===")
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
        
        return metrics


# Usage
if __name__ == "__main__":
    trainer = YOLOv8WeaponTrainer(
        data_yaml='data/weapons/data.yaml',
        model_name='yolov8n.pt'
    )
    
    # Train
    print("Starting YOLOv8 training...")
    results = trainer.train(
        epochs=30,
        batch_size=16,
        img_size=416,
        lr=0.001
    )
    
    # Validate
    best_weights = 'models/yolov8_weapon/weapon_detection/weights/best.pt'
    val_results = trainer.validate(best_weights)
    
    # Export metrics
    metrics = trainer.export_metrics(val_results)