"""
Integrated VisionGuard System: YOLOv8 + ResNet-18
"""

import torch
import cv2
import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path
from ultralytics import YOLO
from torchvision import transforms
import json
from datetime import datetime

# Import ResNet model
from step3_dual_branch_resnet18 import DualBranchResNet18


class VisionGuardSystem:
    def __init__(self, 
                 yolo_weights,
                 resnet_weights,
                 abuse_threshold=0.7,
                 device=None):
        """
        Integrated VisionGuard System
        
        Args:
            yolo_weights: Path to YOLOv8 weights
            resnet_weights: Path to ResNet-18 weights
            abuse_threshold: Probability threshold for abuse detection
            device: torch device
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.abuse_threshold = abuse_threshold
        
        # Load YOLOv8 for weapon detection
        print("Loading YOLOv8 model...")
        self.yolo_model = YOLO(yolo_weights)
        
        # Load ResNet-18 for abuse detection
        print("Loading ResNet-18 model...")
        self.resnet_model = DualBranchResNet18(num_classes=2, pretrained=False)
        checkpoint = torch.load(resnet_weights, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.resnet_model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.resnet_model.load_state_dict(checkpoint)
        self.resnet_model = self.resnet_model.to(self.device)
        self.resnet_model.eval()
        
        # Transforms for abuse detection
        self.abuse_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print("VisionGuard System initialized successfully!")
    
    def detect_weapons(self, frame):
        """
        Detect weapons using YOLOv8
        
        Returns:
            detections: List of detected weapons with bounding boxes
        """
        results = self.yolo_model(frame, verbose=False)[0]
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = results.names[cls]
            
            detections.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': conf,
                'class': class_name
            })
        
        return detections
    
    def detect_abuse(self, frame):
        """
        Detect abuse/violence using ResNet-18
        
        Returns:
            is_abusive: Boolean
            abuse_probability: Float
        """
        # Convert frame to PIL Image
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Create RGB and edge versions
        rgb_img = self.abuse_transform(pil_img).unsqueeze(0).to(self.device)
        edge_img = self.abuse_transform(pil_img.filter(ImageFilter.FIND_EDGES)).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.resnet_model(rgb_img, edge_img)
            probs = torch.softmax(outputs, dim=1)
            abuse_prob = float(probs[0, 1])  # Probability of abusive class
        
        is_abusive = abuse_prob >= self.abuse_threshold
        
        return is_abusive, abuse_prob
    
    def process_frame(self, frame):
        """
        Process a single frame through both models
        
        Returns:
            result: Dictionary containing all detections and flags
        """
        # Weapon detection
        weapons = self.detect_weapons(frame)
        
        # Abuse detection
        is_abusive, abuse_prob = self.detect_abuse(frame)
        
        # Generate risk flag
        risk_flag = len(weapons) > 0 or is_abusive
        
        result = {
            'timestamp': datetime.now().isoformat(),
            'weapons_detected': len(weapons) > 0,
            'weapons': weapons,
            'abuse_detected': is_abusive,
            'abuse_probability': abuse_prob,
            'risk_flag': risk_flag,
            'alert_level': self._get_alert_level(weapons, is_abusive)
        }
        
        return result
    
    def _get_alert_level(self, weapons, is_abusive):
        """
        Determine alert level based on detections
        """
        if len(weapons) > 0 and is_abusive:
            return "CRITICAL"
        elif len(weapons) > 0 or is_abusive:
            return "HIGH"
        else:
            return "NORMAL"
    
    def visualize_results(self, frame, result):
        """
        Visualize detection results on frame
        """
        vis_frame = frame.copy()
        
        # Draw weapon bounding boxes
        for weapon in result['weapons']:
            x1, y1, x2, y2 = weapon['bbox']
            conf = weapon['confidence']
            cls = weapon['class']
            
            # Draw box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # Draw label
            label = f"{cls}: {conf:.2f}"
            cv2.putText(vis_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Draw abuse detection result
        abuse_text = f"Abuse: {result['abuse_probability']:.2f}"
        abuse_color = (0, 0, 255) if result['abuse_detected'] else (0, 255, 0)
        cv2.putText(vis_frame, abuse_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, abuse_color, 2)
        
        # Draw alert level
        alert_text = f"Alert: {result['alert_level']}"
        alert_colors = {
            'NORMAL': (0, 255, 0),
            'HIGH': (0, 165, 255),
            'CRITICAL': (0, 0, 255)
        }
        alert_color = alert_colors[result['alert_level']]
        cv2.putText(vis_frame, alert_text, (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 2)
        
        return vis_frame
    
    def process_video(self, video_path, output_path=None, save_json=True):
        """
        Process entire video file
        """
        cap = cv2.VideoCapture(video_path)
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        all_results = []
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            result = self.process_frame(frame)
            result['frame_number'] = frame_count
            all_results.append(result)
            
            # Visualize
            vis_frame = self.visualize_results(frame, result)
            
            if output_path:
                out.write(vis_frame)
            
            # Display (optional)
            cv2.imshow('VisionGuard', vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")
        
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
        
        # Save JSON results
        if save_json:
            json_path = Path(output_path).parent / f"{Path(video_path).stem}_results.json"
            with open(json_path, 'w') as f:
                json.dump(all_results, f, indent=2)
            print(f"Results saved to {json_path}")
        
        return all_results
    
    def process_realtime(self, camera_id=0):
        """
        Process real-time camera feed
        """
        cap = cv2.VideoCapture(camera_id)
        
        print("Starting real-time processing. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            result = self.process_frame(frame)
            
            # Visualize
            vis_frame = self.visualize_results(frame, result)
            
            # Display
            cv2.imshow('VisionGuard - Real-time', vis_frame)
            
            # Alert if risk detected
            if result['risk_flag']:
                print(f"⚠️  ALERT: {result['alert_level']} - {datetime.now()}")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


# Usage
if __name__ == "__main__":
    # Initialize system
    system = VisionGuardSystem(
        yolo_weights='models/yolov8_weapon/weapon_detection/weights/best.pt',
        resnet_weights='models/resnet18_abuse/best_model.pth',
        abuse_threshold=0.7
    )
    
    # Process video
    results = system.process_video(
        video_path='test_video.mp4',
        output_path='outputs/results/output_video.mp4',
        save_json=True
    )
    
    # Or process real-time
    # system.process_realtime(camera_id=0)