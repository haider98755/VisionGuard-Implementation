## Usage Examples

### Complete Pipeline from Scratch

```bash
# Run everything at once
python step8_complete_pipeline.py \
    --preprocess \
    --train-yolo \
    --train-resnet \
    --inference \
    --evaluate \
    --weapon-data-source /path/to/weapon/dataset \
    --abuse-data-source /path/to/abuse/dataset \
    --video-path test_video.mp4 \
    --output-video outputs/results/output.mp4 \
    --results-json outputs/results/test_video_results.json
```

### Step-by-Step Execution

#### 1. Data Preprocessing Only
```bash
python step8_complete_pipeline.py \
    --preprocess \
    --weapon-data-source /path/to/weapon/dataset \
    --abuse-data-source /path/to/abuse/dataset
```

#### 2. Train YOLOv8 Only
```bash
python step8_complete_pipeline.py \
    --train-yolo \
    --yolo-epochs 30 \
    --yolo-batch-size 16
```

#### 3. Train ResNet-18 Only
```bash
python step8_complete_pipeline.py \
    --train-resnet \
    --resnet-epochs 20 \
    --resnet-batch-size 32
```

#### 4. Run Inference on Video
```bash
python step8_complete_pipeline.py \
    --inference \
    --video-path input.mp4 \
    --output-video outputs/output.mp4 \
    --yolo-weights models/yolov8_weapon/weapon_detection/weights/best.pt \
    --resnet-weights models/resnet18_abuse/best_model.pth
```

#### 5. Run Real-time Inference
```bash
python step8_complete_pipeline.py \
    --inference \
    --realtime \
    --yolo-weights models/yolov8_weapon/weapon_detection/weights/best.pt \
    --resnet-weights models/resnet18_abuse/best_model.pth
```

#### 6. Evaluate Results
```bash
python step8_complete_pipeline.py \
    --evaluate \
    --results-json outputs/results/test_video_results.json
```

### Direct Script Usage

#### Individual Training Scripts

```bash
# Train YOLOv8
python step4_train_yolov8_weapon.py

# Train ResNet-18
python step5_train_resnet18_abuse.py
```

#### Inference Script

```python
from step6_integrated_inference import VisionGuardSystem

# Initialize
system = VisionGuardSystem(
    yolo_weights='models/yolov8_weapon/weapon_detection/weights/best.pt',
    resnet_weights='models/resnet18_abuse/best_model.pth',
    abuse_threshold=0.7
)

# Process video
results = system.process_video(
    video_path='test.mp4',
    output_path='output.mp4',
    save_json=True
)

# Real-time
system.process_realtime(camera_id=0)
```

### Python API Usage

```python
# Complete workflow in Python

# 1. Preprocessing
from step2_weapon_data_preprocessing import WeaponDataPreprocessor
from step2_abuse_data_preprocessing import AbuseDataPreprocessor

weapon_prep = WeaponDataPreprocessor('source', 'data/weapons')
weapon_prep.preprocess_all()

abuse_prep = AbuseDataPreprocessor('source', 'data/abuse')
abuse_prep.preprocess_all()

# 2. Training
from step4_train_yolov8_weapon import YOLOv8WeaponTrainer
from step5_train_resnet18_abuse import ResNet18AbuseTrainer

yolo_trainer = YOLOv8WeaponTrainer('data/weapons/data.yaml')
yolo_trainer.train(epochs=30)

resnet_trainer = ResNet18AbuseTrainer('data/abuse')
resnet_trainer.train(epochs=20)

# 3. Inference
from step6_integrated_inference import VisionGuardSystem

system = VisionGuardSystem(
    yolo_weights='models/yolov8_weapon/weapon_detection/weights/best.pt',
    resnet_weights='models/resnet18_abuse/best_model.pth'
)
results = system.process_video('test.mp4', 'output.mp4')

# 4. Evaluation
from step7_evaluation_metrics import VisionGuardEvaluator

evaluator = VisionGuardEvaluator('outputs/results/test_video_results.json')
evaluator.calculate_system_metrics()
evaluator.plot_timeline()
```
```