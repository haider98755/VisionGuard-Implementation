"""
Dual-Branch ResNet-18 Architecture for Abuse Detection
"""

import torch
import torch.nn as nn
from torchvision import models

class DualBranchResNet18(nn.Module):
    """
    ResNet-18 with dual branches: RGB and Edge processing
    """
    def __init__(self, num_classes=2, pretrained=True):
        super(DualBranchResNet18, self).__init__()
        
        # RGB branch
        self.rgb_branch = models.resnet18(pretrained=pretrained)
        # Remove the final FC layer
        self.rgb_features = nn.Sequential(*list(self.rgb_branch.children())[:-1])
        
        # Edge branch
        self.edge_branch = models.resnet18(pretrained=pretrained)
        # Remove the final FC layer
        self.edge_features = nn.Sequential(*list(self.edge_branch.children())[:-1])
        
        # Combined classifier
        # Each branch outputs 512 features, so combined is 1024
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512 * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, rgb_img, edge_img):
        # Process RGB branch
        rgb_feat = self.rgb_features(rgb_img)
        rgb_feat = rgb_feat.view(rgb_feat.size(0), -1)
        
        # Process Edge branch
        edge_feat = self.edge_features(edge_img)
        edge_feat = edge_feat.view(edge_feat.size(0), -1)
        
        # Concatenate features
        combined_feat = torch.cat([rgb_feat, edge_feat], dim=1)
        
        # Final classification
        output = self.classifier(combined_feat)
        return output


# Test the model
if __name__ == "__main__":
    model = DualBranchResNet18(num_classes=2, pretrained=True)
    
    # Test forward pass
    rgb_test = torch.randn(4, 3, 224, 224)
    edge_test = torch.randn(4, 3, 224, 224)
    
    output = model(rgb_test, edge_test)
    print(f"Output shape: {output.shape}")  # Should be [4, 2]