"""
Training Script for Dual-Branch ResNet-18 Abuse Detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import matplotlib.pyplot as plt

# Import from previous files
import sys
sys.path.append('src')
from step2_abuse_data_preprocessing import DualBranchAbuseDataset, get_abuse_transforms
from step3_dual_branch_resnet18 import DualBranchResNet18


class ResNet18AbuseTrainer:
    def __init__(self, data_dir, model_save_dir='models/resnet18_abuse', device=None):
        self.data_dir = Path(data_dir)
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def prepare_data(self, batch_size=32):
        """
        Prepare data loaders
        """
        train_dataset = DualBranchAbuseDataset(
            self.data_dir, 
            split='train',
            transform=get_abuse_transforms('train')
        )
        
        val_dataset = DualBranchAbuseDataset(
            self.data_dir,
            split='val',
            transform=get_abuse_transforms('val')
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        print(f"Train batches: {len(self.train_loader)}")
        print(f"Val batches: {len(self.val_loader)}")
    
    def train_epoch(self, model, criterion, optimizer):
        """
        Train for one epoch
        """
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc="Training")
        for rgb_imgs, edge_imgs, labels in pbar:
            rgb_imgs = rgb_imgs.to(self.device)
            edge_imgs = edge_imgs.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            outputs = model(rgb_imgs, edge_imgs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, model, criterion):
        """
        Validate for one epoch
        """
        model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for rgb_imgs, edge_imgs, labels in tqdm(self.val_loader, desc="Validation"):
                rgb_imgs = rgb_imgs.to(self.device)
                edge_imgs = edge_imgs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = model(rgb_imgs, edge_imgs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of abusive class
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return epoch_loss, epoch_acc, all_labels, all_preds, all_probs
    
    def train(self, epochs=20, batch_size=32, lr=0.0001):
        """
        Complete training pipeline
        """
        # Prepare data
        self.prepare_data(batch_size)
        
        # Initialize model
        model = DualBranchResNet18(num_classes=2, pretrained=True)
        model = model.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )
        
        # Training loop
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            print(f"\n=== Epoch {epoch+1}/{epochs} ===")
            
            # Train
            train_loss, train_acc = self.train_epoch(model, criterion, optimizer)
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            
            # Validate
            val_loss, val_acc, val_labels, val_preds, val_probs = self.validate_epoch(model, criterion)
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss
                }, self.model_save_dir / 'best_model.pth')
                print(f"✓ Saved best model with val_acc: {val_acc:.4f}")
        
        # Save final model
        torch.save(model.state_dict(), self.model_save_dir / 'final_model.pth')
        
        return model, self.history
    
    def plot_training_history(self):
        """
        Plot training history
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.history['train_loss'], label='Train Loss')
        ax1.plot(self.history['val_loss'], label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.history['train_acc'], label='Train Acc')
        ax2.plot(self.history['val_acc'], label='Val Acc')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'training_history.png', dpi=300)
        plt.show()
    
    def evaluate(self, model_path=None):
        """
        Evaluate on test set
        """
        if model_path is None:
            model_path = self.model_save_dir / 'best_model.pth'
        
        # Load model
        model = DualBranchResNet18(num_classes=2, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        model = model.to(self.device)
        model.eval()
        
        # Test dataset
        test_dataset = DualBranchAbuseDataset(
            self.data_dir,
            split='test',
            transform=get_abuse_transforms('test')
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4
        )
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for rgb_imgs, edge_imgs, labels in tqdm(test_loader, desc="Testing"):
                rgb_imgs = rgb_imgs.to(self.device)
                edge_imgs = edge_imgs.to(self.device)
                
                outputs = model(rgb_imgs, edge_imgs)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        roc_auc = roc_auc_score(all_labels, all_probs)
        
        print("\n=== Test Set Metrics ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        
        print("\n=== Classification Report ===")
        print(classification_report(all_labels, all_preds, 
                                    target_names=['Normal', 'Abusive']))
        
        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }


# Usage
if __name__ == "__main__":
    trainer = ResNet18AbuseTrainer(
        data_dir='data/abuse',
        model_save_dir='models/resnet18_abuse'
    )
    
    # Train
    model, history = trainer.train(
        epochs=20,
        batch_size=32,
        lr=0.0001
    )
    
    # Plot history
    trainer.plot_training_history()
    
    # Evaluate
    metrics = trainer.evaluate()