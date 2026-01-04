## 1. Environment Setup

### 1.1 Install Required Libraries

```bash
# Create virtual environment
python -m venv visionguard_env
source visionguard_env/bin/activate  # On Windows: visionguard_env\Scripts\activate

# Install core dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics  # For YOLOv8
pip install opencv-python
pip install pillow
pip install numpy
pip install matplotlib
pip install scikit-learn
pip install pandas
pip install tqdm
pip install albumentations
pip install tensorboard
```

### 1.2 Create Project Structure

```bash
VisionGuard/
├── data/
│   ├── weapons/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── labels/
│   │       ├── train/
│   │       ├── val/
│   │       └── test/
│   └── abuse/
│       ├── train/
│       │   ├── abusive/
│       │   └── normal/
│       ├── val/
│       │   ├── abusive/
│       │   └── normal/
│       └── test/
│           ├── abusive/
│           └── normal/
├── models/
│   ├── yolov8_weapon/
│   └── resnet18_abuse/
├── configs/
├── src/
│   ├── data_preprocessing/
│   ├── training/
│   ├── inference/
│   └── utils/
├── outputs/
│   ├── results/
│   └── logs/
└── notebooks/
```
```