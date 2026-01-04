"""
Data Preprocessing for Weapon Detection (YOLOv8)
"""

import os
import shutil
from pathlib import Path
import cv2
import yaml
from tqdm import tqdm

class WeaponDataPreprocessor:
    def __init__(self, source_dir, target_dir, img_size=416):
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.img_size = img_size
        
    def resize_and_copy_images(self, split='train'):
        """
        Resize images to 416x416 for YOLOv8
        """
        source_img_dir = self.source_dir / 'images' / split
        target_img_dir = self.target_dir / 'images' / split
        target_img_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy and resize images
        for img_path in tqdm(list(source_img_dir.glob('*.jpg')), desc=f"Processing {split} images"):
            img = cv2.imread(str(img_path))
            if img is not None:
                # Resize to 416x416
                resized_img = cv2.resize(img, (self.img_size, self.img_size))
                target_path = target_img_dir / img_path.name
                cv2.imwrite(str(target_path), resized_img)
    
    def copy_labels(self, split='train'):
        """
        Copy YOLO format labels
        """
        source_label_dir = self.source_dir / 'labels' / split
        target_label_dir = self.target_dir / 'labels' / split
        target_label_dir.mkdir(parents=True, exist_ok=True)
        
        for label_path in source_label_dir.glob('*.txt'):
            shutil.copy(str(label_path), str(target_label_dir / label_path.name))
    
    def create_yaml_config(self, class_names=['gun', 'knife']):
        """
        Create dataset YAML configuration for YOLOv8
        """
        config = {
            'path': str(self.target_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(class_names),
            'names': class_names
        }
        
        config_path = self.target_dir / 'data.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        print(f"Config saved to {config_path}")
        return config_path
    
    def preprocess_all(self):
        """
        Run complete preprocessing pipeline
        """
        for split in ['train', 'val', 'test']:
            print(f"\n=== Processing {split} split ===")
            self.resize_and_copy_images(split)
            self.copy_labels(split)
        
        config_path = self.create_yaml_config()
        return config_path


# Usage
if __name__ == "__main__":
    preprocessor = WeaponDataPreprocessor(
        source_dir='path/to/raw/weapon/dataset',
        target_dir='data/weapons'
    )
    config_path = preprocessor.preprocess_all()