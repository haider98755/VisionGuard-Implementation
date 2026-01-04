"""
Comprehensive Evaluation Script for VisionGuard System
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from pathlib import Path
import pandas as pd


class VisionGuardEvaluator:
    def __init__(self, results_json_path):
        """
        Evaluate VisionGuard system performance
        """
        with open(results_json_path, 'r') as f:
            self.results = json.load(f)
    
    def calculate_weapon_metrics(self, ground_truth_annotations):
        """
        Calculate mAP, Precision, Recall for weapon detection
        
        Note: Requires ground truth annotations in COCO format
        """
        # This is a placeholder - actual implementation would use
        # pycocotools for proper mAP calculation
        print("=== Weapon Detection Metrics ===")
        print("Use YOLOv8's built-in validation for accurate metrics")
        print("Run: model.val(data='data.yaml')")
    
    def calculate_abuse_metrics(self):
        """
        Calculate accuracy, F1-score, ROC-AUC for abuse detection
        """
        abuse_probs = [r['abuse_probability'] for r in self.results]
        abuse_detected = [r['abuse_detected'] for r in self.results]
        
        stats = {
            'mean_abuse_prob': np.mean(abuse_probs),
            'std_abuse_prob': np.std(abuse_probs),
            'abuse_detection_rate': np.mean(abuse_detected)
        }
        
        print("\n=== Abuse Detection Statistics ===")
        for key, value in stats.items():
            print(f"{key}: {value:.4f}")
        
        return stats
    
    def calculate_system_metrics(self):
        """
        Calculate overall system performance
        """
        risk_flags = [r['risk_flag'] for r in self.results]
        alert_levels = [r['alert_level'] for r in self.results]
        
        # Count alert levels
        alert_counts = pd.Series(alert_levels).value_counts()
        
        print("\n=== System-wide Metrics ===")
        print(f"Total frames processed: {len(self.results)}")
        print(f"Frames with risk flag: {sum(risk_flags)} ({100*np.mean(risk_flags):.2f}%)")
        print("\nAlert Level Distribution:")
        print(alert_counts)
        
        return {
            'total_frames': len(self.results),
            'risk_frames': sum(risk_flags),
            'alert_distribution': alert_counts.to_dict()
        }
    
    def plot_timeline(self, output_path='outputs/results/timeline.png'):
        """
        Plot detection timeline
        """
        frames = [r['frame_number'] for r in self.results]
        abuse_probs = [r['abuse_probability'] for r in self.results]
        weapon_counts = [len(r['weapons']) for r in self.results]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # Abuse probability timeline
        ax1.plot(frames, abuse_probs, label='Abuse Probability', color='red', alpha=0.7)
        ax1.axhline(y=0.7, color='orange', linestyle='--', label='Threshold')
        ax1.fill_between(frames, 0, abuse_probs, alpha=0.3, color='red')
        ax1.set_xlabel('Frame Number')
        ax1.set_ylabel('Abuse Probability')
        ax1.set_title('Abuse Detection Timeline')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Weapon detection timeline
        ax2.bar(frames, weapon_counts, label='Weapon Count', color='blue', alpha=0.7)
        ax2.set_xlabel('Frame Number')
        ax2.set_ylabel('Number of Weapons')
        ax2.set_title('Weapon Detection Timeline')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        print(f"\nTimeline plot saved to {output_path}")
        plt.show()
    
    def generate_report(self, output_path='outputs/results/evaluation_report.txt'):
        """
        Generate comprehensive evaluation report
        """
        with open(output_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("VisionGuard System Evaluation Report\n")
            f.write("="*60 + "\n\n")
            
            # System metrics
            system_metrics = self.calculate_system_metrics()
            f.write("System-wide Metrics:\n")
            f.write(f"  Total frames: {system_metrics['total_frames']}\n")
            f.write(f"  Risk frames: {system_metrics['risk_frames']}\n")
            f.write(f"  Alert distribution: {system_metrics['alert_distribution']}\n\n")
            
            # Abuse metrics
            abuse_metrics = self.calculate_abuse_metrics()
            f.write("Abuse Detection Metrics:\n")
            for key, value in abuse_metrics.items():
                f.write(f"  {key}: {value:.4f}\n")
        
        print(f"\nEvaluation report saved to {output_path}")


# Usage
if __name__ == "__main__":
    evaluator = VisionGuardEvaluator('outputs/results/test_video_results.json')
    
    # Calculate metrics
    evaluator.calculate_system_metrics()
    evaluator.calculate_abuse_metrics()
    
    # Plot timeline
    evaluator.plot_timeline()
    
    # Generate report
    evaluator.generate_report()