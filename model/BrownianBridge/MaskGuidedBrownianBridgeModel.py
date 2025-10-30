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
    # Removed weights_only=True for PyTorch 1.12.1 compatibility
    ckpt = torch.load(checkpoint_path, map_location='cpu')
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
        self.log_lambda_seg = nn.Parameter(torch.tensor(0.01))  # λ for segmentation loss
        self.log_lambda_recon = nn.Parameter(torch.tensor(0.01))  # λ for reconstruction loss
        
        print(f"Loaded frozen UNet for mask guidance")
        print(f"Initial λ_seg: {self.log_lambda_seg.item():.3f}, λ_recon: {self.log_lambda_recon.item():.3f}")
        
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
        assert isinstance(self.log_lambda_seg, nn.Parameter), "lambda_seg must be nn.Parameter"
        assert isinstance(self.log_lambda_recon, nn.Parameter), "lambda_recon must be nn.Parameter"
        
        # Check that they require gradients
        assert self.log_lambda_seg.requires_grad, "lambda_seg must require gradients"
        assert self.log_lambda_recon.requires_grad, "lambda_recon must require gradients"
        
        # Print parameter info
        total_params = sum(p.numel() for p in self.get_parameters())
        lambda_params = self.log_lambda_seg.numel() + self.log_lambda_recon.numel()
        print(f"Total trainable parameters: {total_params:,}")
        print(f"Lambda parameters: {lambda_params:,} (λ_seg: {self.log_lambda_seg.numel()}, λ_recon: {self.log_lambda_recon.numel()})")
        print(f"Lambda parameters are trainable: ✓")

    def forward(self, x, y, context=None):
        """
        Forward pass with mask conditioning and frozen UNet guidance.
        Args:
            x: follow-up image (1 channel grayscale)
            y: baseline image (1 channel grayscale) 
            context: mask for conditioning (1 channel grayscale)
        """
        # Call parent forward with mask conditioning
        bbdm_loss, log_dict = super().forward(x, y, context)

        return bbdm_loss, log_dict

    def p_losses(self, x0, y, context, t, noise=None):
        """
        Override p_losses to add frozen UNet mask guidance loss.
        Args (BBDM convention):
            x0: follow-up image (target to generate, 1 channel)
            y: baseline image (starting condition, 1 channel)
            context: mask for conditioning (1 channel)
        """
        # Call parent p_losses to get original BBDM loss and reconstruction
        bbdm_loss, log_dict = super().p_losses(x0, y, context, t, noise)
        
        # Get reconstructed follow-up from log_dict (x0_recon is reconstructed target)
        reconstructed_followup = log_dict['x0_recon']
        
        # Add mask guidance loss using frozen UNet: (baseline, reconstructed_followup, mask)
        mask_loss = self._compute_mask_guidance_loss(y, reconstructed_followup, context)
        
        # Combine losses with adaptive balancing: e^(λ) * loss + λ
        total_loss = (
            torch.exp(-self.log_lambda_recon) * bbdm_loss + self.log_lambda_recon +
            torch.exp(-self.log_lambda_seg)   * mask_loss   + self.log_lambda_seg
        )
        
        # Update log dict
        log_dict['mask_loss'] = mask_loss.detach()
        log_dict['total_loss'] = total_loss.detach()
        
        # Add lambda values for monitoring
        log_dict['lambda_seg'] = self.log_lambda_seg.item()
        log_dict['lambda_recon'] = self.log_lambda_recon.item()
        
        return total_loss, log_dict

    def _compute_mask_guidance_loss(self, baseline, reconstructed_followup, mask):
        """
        Compute mask guidance loss using frozen UNet.
        Uses your working loss implementations that expect logits.
        """
        # Concatenate baseline and reconstructed follow-up for UNet input
        unet_input = torch.cat([baseline, reconstructed_followup], dim=1)  # [baseline, follow_up] = 2 channels
        
        # Ensure UNet input is on the correct device
        unet_input = unet_input.to(next(self.frozen_unet.parameters()).device)
        
        with torch.cuda.amp.autocast():
            pred_logits = self.frozen_unet(unet_input)  # Keep as logits, don't apply sigmoid
        
        # Use your working loss functions that expect logits
        f_beta_loss = self._fbeta_loss(pred_logits, mask, beta=2)
        bce_loss = self._weighted_bce(pred_logits, mask)
        
        # Combine losses (equal weighting)
        mask_loss = f_beta_loss + bce_loss
        
        return mask_loss

    def _weighted_bce(self, predicted_logits, ground_truth, max_pw=800.0, eps=1e-7):
        B = ground_truth.size(0)
        t = ground_truth.view(B, -1)
        pos = t.sum(dim=1)
        total = t.size(1)
        neg = total - pos
        pos_weight_b = (neg / (pos + eps)).clamp(1.0, max_pw)  # [B]

        crit = nn.BCEWithLogitsLoss(reduction='none')
        per_pixel = crit(predicted_logits, ground_truth).view(B, -1)  # [B, N]
        per_sample = per_pixel.mean(dim=1) * pos_weight_b            # [B]
        return per_sample.mean()



    def _fbeta_loss(self, predicted_logits, ground_truth, beta=2, eps=1e-7):
        """
        Per-sample F-beta (default beta=2), then mean across batch.
        predicted_logits, ground_truth: [B,1,H,W]
        """
        prob = torch.sigmoid(predicted_logits)          # [B,1,H,W]
        B = prob.shape[0]
        prob = prob.view(B, -1)
        tgt  = ground_truth.view(B, -1)

        tp = (prob * tgt).sum(dim=1)
        fp = (prob * (1 - tgt)).sum(dim=1)
        fn = ((1 - prob) * tgt).sum(dim=1)

        prec = tp / (tp + fp + eps)
        rec  = tp / (tp + fn + eps)

        beta2 = beta * beta
        fbeta = (1 + beta2) * (prec * rec) / (beta2 * prec + rec + eps)
        return (1.0 - fbeta).mean()


    def get_parameters(self):
        """
        Override to include learnable loss parameters.
        Returns all trainable parameters including the adaptive loss weights.
        """
        # Get original BBDM parameters (denoise_fn parameters)
        bbdm_params = list(super().get_parameters())
        
        # Add learnable loss parameters
        loss_params = [self.log_lambda_seg, self.log_lambda_recon]
        
        # Return combined parameters
        return bbdm_params + loss_params
