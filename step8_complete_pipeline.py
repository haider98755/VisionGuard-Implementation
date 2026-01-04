"""
Complete End-to-End Pipeline for VisionGuard System
"""

import argparse
from pathlib import Path

# Import all components
from step2_weapon_data_preprocessing import WeaponDataPreprocessor
from step2_abuse_data_preprocessing import AbuseDataPreprocessor
from step4_train_yolov8_weapon import YOLOv8WeaponTrainer
from step5_train_resnet18_abuse import ResNet18AbuseTrainer
from step6_integrated_inference import VisionGuardSystem
from step7_evaluation_metrics import VisionGuardEvaluator


def run_complete_pipeline(args):
    """
    Run the complete VisionGuard pipeline
    """
    print("\n" + "="*60)
    print("VisionGuard Complete Pipeline")
    print("="*60 + "\n")
    
    # Step 1: Data Preprocessing
    if args.preprocess:
        print("\n### STEP 1: Data Preprocessing ###\n")
        
        # Weapon data
        print("Preprocessing weapon dataset...")
        weapon_preprocessor = WeaponDataPreprocessor(
            source_dir=args.weapon_data_source,
            target_dir='data/weapons'
        )
        weapon_config = weapon_preprocessor.preprocess_all()
        
        # Abuse data
        print("\nPreprocessing abuse dataset...")
        abuse_preprocessor = AbuseDataPreprocessor(
            source_dir=args.abuse_data_source,
            target_dir='data/abuse'
        )
        abuse_preprocessor.preprocess_all()
    
    # Step 2: Train YOLOv8
    if args.train_yolo:
        print("\n### STEP 2: Training YOLOv8 for Weapon Detection ###\n")
        
        yolo_trainer = YOLOv8WeaponTrainer(
            data_yaml='data/weapons/data.yaml',
            model_name='yolov8n.pt'
        )
        
        yolo_results = yolo_trainer.train(
            epochs=args.yolo_epochs,
            batch_size=args.yolo_batch_size,
            img_size=416,
            lr=0.001
        )
        
        # Validate
        yolo_trainer.validate('models/yolov8_weapon/weapon_detection/weights/best.pt')
    
    # Step 3: Train ResNet-18
    if args.train_resnet:
        print("\n### STEP 3: Training ResNet-18 for Abuse Detection ###\n")
        
        resnet_trainer = ResNet18AbuseTrainer(
            data_dir='data/abuse',
            model_save_dir='models/resnet18_abuse'
        )
        
        model, history = resnet_trainer.train(
            epochs=args.resnet_epochs,
            batch_size=args.resnet_batch_size,
            lr=0.0001
        )
        
        # Plot and evaluate
        resnet_trainer.plot_training_history()
        resnet_trainer.evaluate()
    
    # Step 4: Integrated Inference
    if args.inference:
        print("\n### STEP 4: Running Integrated Inference ###\n")
        
        system = VisionGuardSystem(
            yolo_weights=args.yolo_weights,
            resnet_weights=args.resnet_weights,
            abuse_threshold=0.7
        )
        
        if args.video_path:
            results = system.process_video(
                video_path=args.video_path,
                output_path=args.output_video,
                save_json=True
            )
        elif args.realtime:
            system.process_realtime(camera_id=0)
    
    # Step 5: Evaluation
    if args.evaluate and args.results_json:
        print("\n### STEP 5: Evaluation ###\n")
        
        evaluator = VisionGuardEvaluator(args.results_json)
        evaluator.calculate_system_metrics()
        evaluator.calculate_abuse_metrics()
        evaluator.plot_timeline()
        evaluator.generate_report()
    
    print("\n" + "="*60)
    print("Pipeline Complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='VisionGuard Complete Pipeline')
    
    # Pipeline stages
    parser.add_argument('--preprocess', action='store_true', help='Run data preprocessing')
    parser.add_argument('--train-yolo', action='store_true', help='Train YOLOv8')
    parser.add_argument('--train-resnet', action='store_true', help='Train ResNet-18')
    parser.add_argument('--inference', action='store_true', help='Run inference')
    parser.add_argument('--evaluate', action='store_true', help='Run evaluation')
    
    # Data paths
    parser.add_argument('--weapon-data-source', type=str, help='Source weapon dataset path')
    parser.add_argument('--abuse-data-source', type=str, help='Source abuse dataset path')
    
    # Training parameters
    parser.add_argument('--yolo-epochs', type=int, default=30, help='YOLOv8 training epochs')
    parser.add_argument('--yolo-batch-size', type=int, default=16, help='YOLOv8 batch size')
    parser.add_argument('--resnet-epochs', type=int, default=20, help='ResNet-18 training epochs')
    parser.add_argument('--resnet-batch-size', type=int, default=32, help='ResNet-18 batch size')
    
    # Inference parameters
    parser.add_argument('--yolo-weights', type=str, 
                       default='models/yolov8_weapon/weapon_detection/weights/best.pt')
    parser.add_argument('--resnet-weights', type=str, 
                       default='models/resnet18_abuse/best_model.pth')
    parser.add_argument('--video-path', type=str, help='Input video path')
    parser.add_argument('--output-video', type=str, help='Output video path')
    parser.add_argument('--realtime', action='store_true', help='Use realtime camera')
    
    # Evaluation parameters
    parser.add_argument('--results-json', type=str, help='Results JSON path for evaluation')
    
    args = parser.parse_args()
    
    # Run pipeline
    run_complete_pipeline(args)