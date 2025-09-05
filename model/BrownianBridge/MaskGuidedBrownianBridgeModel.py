import torch
import torch.nn as nn
import torch.nn.functional as F
from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from glasses.models import UNet
from Register import Registers


class UNetC(torch.nn.Module):
    """Wrapper class for UNet with custom number of classes"""
    def __init__(self, n_classes):
        super(UNetC, self).__init__()
        self.net = UNet(n_classes=n_classes, in_channels=2)

    def forward(self, x):
        out = self.net(x)
        return out


def adjust_keys(state_dict, orig_key, replace_key):
    """Adjust state dict keys by replacing orig_key with replace_key"""
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace(orig_key, replace_key)
        new_state_dict[new_key] = value
    return new_state_dict


def load_segmentation_model(checkpoint_path, device):
    """
    Loads the segmentation model from the given checkpoint path, freezes its weights,
    and moves it to the correct device (GPU or CPU).
    """
    # Define the model architecture
    segmentation_model = UNetC(n_classes=1)
    
    # Load the model weights from the checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    ckpt = adjust_keys(ckpt, "norm", "bn")
    segmentation_model.load_state_dict(ckpt)
    
    # Freeze the model's parameters (no gradient updates)
    for param in segmentation_model.parameters():
        param.requires_grad = False
    
    # Set the model to evaluation mode
    segmentation_model.eval()
    
    # Move the model to the correct device (GPU if available)
    segmentation_model.to(device)
    
    return segmentation_model


class MaskGuidedBrownianBridgeModel(BrownianBridgeModel):
    """
    Mask-Guided Brownian Bridge Model that extends the original BBDM with frozen segmentation UNet.
    Input: stacked [baseline, mask] -> Target: follow_up
    All images are grayscale (1 channel) for efficiency.
    """
    def __init__(self, model_config):
        super().__init__(model_config)
        
        # Load frozen UNet for segmentation
        self.frozen_unet = self._load_frozen_unet(model_config)
        
        # Freeze the UNet parameters
        for param in self.frozen_unet.parameters():
            param.requires_grad = False
        self.frozen_unet.eval()
        
        # Learnable loss balancing parameters
        self.lambda_seg = nn.Parameter(torch.tensor(0.1))  # λ for segmentation loss
        self.lambda_recon = nn.Parameter(torch.tensor(1.0))  # λ for reconstruction loss
        
        print(f"Loaded frozen UNet for mask guidance")
        print(f"Initial λ_seg: {self.lambda_seg.item():.3f}, λ_recon: {self.lambda_recon.item():.3f}")
        
        # Verify parameter setup
        self._verify_parameters()

    def _load_frozen_unet(self, model_config):
        """Load pre-trained UNet from glasses library with custom checkpoint handling"""
        # Check if custom weights path is provided
        if hasattr(model_config.frozen_unet, 'weights_path') and model_config.frozen_unet.weights_path:
            # Use the helper function to load the segmentation model with custom weights
            # Device will be set later when the main model is moved to device
            unet = load_segmentation_model(model_config.frozen_unet.weights_path, 'cpu')
            print(f"Loaded frozen UNet with custom weights from {model_config.frozen_unet.weights_path}")
        else:
            # Create UNet using glasses UNet class with default weights
            unet = UNetC(n_classes=model_config.frozen_unet.n_classes)
            
            # Freeze the model's parameters (no gradient updates)
            for param in unet.parameters():
                param.requires_grad = False
            
            # Set the model to evaluation mode
            unet.eval()
            print("Created frozen UNet with default initialization (no pre-trained weights)")
        
        return unet

    def _verify_parameters(self):
        """Verify that lambda parameters are properly set up as trainable parameters."""
        # Check that lambda parameters are nn.Parameter objects
        assert isinstance(self.lambda_seg, nn.Parameter), "lambda_seg must be nn.Parameter"
        assert isinstance(self.lambda_recon, nn.Parameter), "lambda_recon must be nn.Parameter"
        
        # Check that they require gradients
        assert self.lambda_seg.requires_grad, "lambda_seg must require gradients"
        assert self.lambda_recon.requires_grad, "lambda_recon must require gradients"
        
        # Print parameter info
        total_params = sum(p.numel() for p in self.get_parameters())
        lambda_params = self.lambda_seg.numel() + self.lambda_recon.numel()
        print(f"Total trainable parameters: {total_params:,}")
        print(f"Lambda parameters: {lambda_params:,} (λ_seg: {self.lambda_seg.numel()}, λ_recon: {self.lambda_recon.numel()})")
        print(f"Lambda parameters are trainable: ✓")

    def forward(self, x, y, context=None):
        """
        Forward pass with mask conditioning and frozen UNet guidance.
        Args:
            x: baseline image (1 channel grayscale)
            y: follow-up image (1 channel grayscale) 
            context: mask for conditioning (1 channel grayscale)
        """
        # Call parent forward with mask conditioning
        bbdm_loss, log_dict = super().forward(x, y, context)

        return bbdm_loss, log_dict

    def p_losses(self, x0, y, context, t, noise=None):
        """
        Override p_losses to add frozen UNet mask guidance loss.
        Args:
            x0: baseline image (1 channel)
            y: follow-up image (1 channel)
            context: mask for conditioning (1 channel)
        """
        # Call parent p_losses to get original BBDM loss and reconstruction
        bbdm_loss, log_dict = super().p_losses(x0, y, context, t, noise)
        
        # In the new approach:
        # x0 = baseline (1 channel)
        # y = follow_up (1 channel)  
        # context = mask (1 channel)
        baseline = x0  # Already single channel baseline
        mask = context  # Mask from conditioning context
        
        # For auxiliary loss, we use the ground truth follow-up during training
        # During inference, we would use the predicted follow-up
        reconstructed_followup = y  # Ground truth follow-up for training
        
        # Add mask guidance loss using frozen UNet
        mask_loss = self._compute_mask_guidance_loss(baseline, reconstructed_followup, mask)
        
        # Combine losses with adaptive balancing: e^(λ) * loss + λ
        total_loss = torch.exp(self.lambda_recon) * bbdm_loss + self.lambda_recon + \
                     torch.exp(self.lambda_seg) * mask_loss + self.lambda_seg
        
        # Update log dict
        log_dict['mask_loss'] = mask_loss
        log_dict['total_loss'] = total_loss
        
        # Add lambda values for monitoring
        log_dict['lambda_seg'] = self.lambda_seg.item()
        log_dict['lambda_recon'] = self.lambda_recon.item()
        
        return total_loss, log_dict

    def _compute_mask_guidance_loss(self, baseline, reconstructed_followup, mask):
        """
        Compute mask guidance loss using frozen UNet.
        Combines F-Beta loss (β=2) for liberal lesion detection and BCE loss for accuracy.
        """
        # Concatenate baseline and reconstructed follow-up for UNet input
        unet_input = torch.cat([baseline, reconstructed_followup], dim=1)  # [baseline, follow_up] = 2 channels
        
        # Ensure UNet input is on the correct device
        unet_input = unet_input.to(next(self.frozen_unet.parameters()).device)
        
        # Get UNet prediction (no need for torch.no_grad since UNet is frozen)
        pred_mask = self.frozen_unet(unet_input)
        
        # Apply sigmoid to get probabilities
        pred_probs = torch.sigmoid(pred_mask)
        
        # Compute F-Beta loss (β=2) for liberal lesion detection
        f_beta_loss = self._f_beta_loss(pred_probs, mask, beta=2.0)
        
        # Compute BCE loss for accuracy  
        bce_loss = F.binary_cross_entropy(pred_probs, mask)
        
        # Combine losses (equal weighting)
        mask_loss = f_beta_loss + bce_loss
        
        return mask_loss

    def _f_beta_loss(self, pred, target, beta=2.0, epsilon=1e-7):
        """
        Compute F-Beta loss for binary segmentation.
        F-Beta = (1 + β²) * precision * recall / (β² * precision + recall)
        """
        # Flatten tensors
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Compute true positives, false positives, false negatives
        tp = (pred_flat * target_flat).sum()
        fp = (pred_flat * (1 - target_flat)).sum()
        fn = ((1 - pred_flat) * target_flat).sum()
        
        # Compute precision and recall
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        
        # Compute F-Beta score
        f_beta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + epsilon)
        
        # Return F-Beta loss (1 - F-Beta score)
        return 1 - f_beta

    def get_parameters(self):
        """
        Override to include learnable loss parameters.
        Returns all trainable parameters including the adaptive loss weights.
        """
        # Get original BBDM parameters (denoise_fn parameters)
        bbdm_params = list(super().get_parameters())
        
        # Add learnable loss parameters
        loss_params = [self.lambda_seg, self.lambda_recon]
        
        # Return combined parameters
        return bbdm_params + loss_params
