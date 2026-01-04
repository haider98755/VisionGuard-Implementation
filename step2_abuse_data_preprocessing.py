"""
Data Preprocessing for Abuse Detection (ResNet-18)
"""

import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageFilter
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class AbuseDataPreprocessor:
    def __init__(self, source_dir, target_dir, img_size=224):
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.img_size = img_size
        
    def resize_and_organize(self, split='train'):
        """
        Resize images to 224x224 and organize into categories
        """
        for category in ['abusive', 'normal']:
            source_cat_dir = self.source_dir / split / category
            target_cat_dir = self.target_dir / split / category
            target_cat_dir.mkdir(parents=True, exist_ok=True)
            
            if not source_cat_dir.exists():
                print(f"Warning: {source_cat_dir} does not exist")
                continue
            
            for img_path in tqdm(list(source_cat_dir.glob('*.*')), 
                                desc=f"Processing {split}/{category}"):
                try:
                    img = Image.open(img_path).convert('RGB')
                    # Resize to 224x224
                    resized_img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
                    target_path = target_cat_dir / img_path.name
                    resized_img.save(target_path)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
    
    def preprocess_all(self):
        """
        Run complete preprocessing pipeline
        """
        for split in ['train', 'val', 'test']:
            print(f"\n=== Processing {split} split ===")
            self.resize_and_organize(split)


class DualBranchAbuseDataset(Dataset):
    """
    Dataset for dual-branch ResNet-18 (RGB + Edge)
    """
    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = Path(data_dir) / split
        self.transform = transform
        self.samples = []
        
        # Load samples
        for label, category in enumerate(['normal', 'abusive']):
            cat_dir = self.data_dir / category
            if cat_dir.exists():
                for img_path in cat_dir.glob('*.*'):
                    self.samples.append((str(img_path), label))
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load RGB image
        rgb_img = Image.open(img_path).convert('RGB')
        
        # Create edge map
        edge_img = rgb_img.filter(ImageFilter.FIND_EDGES)
        
        if self.transform:
            rgb_img = self.transform(rgb_img)
            edge_img = self.transform(edge_img)
        
        return rgb_img, edge_img, label


def get_abuse_transforms(split='train'):
    """
    Get data augmentation transforms for abuse detection
    """
    if split == 'train':
        return transforms.Compose([
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])


# Usage
if __name__ == "__main__":
    preprocessor = AbuseDataPreprocessor(
        source_dir='path/to/raw/abuse/dataset',
        target_dir='data/abuse'
    )
    preprocessor.preprocess_all()