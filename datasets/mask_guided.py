import os
from pathlib import Path
from datasets.custom import CustomAlignedDataset
from datasets.utils import get_image_paths_from_dir
from Register import Registers
import torch


@Registers.datasets.register_with_name('mask_guided')
class MaskGuidedDataset(CustomAlignedDataset):
    """
    Mask-Guided Dataset that extends CustomAlignedDataset to include annotation masks.
    Returns triplet: (follow_up, baseline, mask) aligned with BBDM convention.
    - follow_up = x0 (target to generate)
    - baseline = y (starting condition) 
    - mask = context (conditioning mask)
    All single channel. Inherits normalizations and augmentations from parent class.
    """
    def __init__(self, dataset_config, stage='train'):
        # Check for inference mode flag
        self.inference_mode = getattr(dataset_config, 'inference_mode', False)
        
        if self.inference_mode:
            # Inference mode: different data structure (A/ and Annotations/ at root level)
            # Initialize parent class but with modified paths for inference structure
            original_path = dataset_config.dataset_path
            
            # Temporarily modify dataset_config for inference structure
            # Create a copy to avoid modifying the original
            import copy
            temp_config = copy.deepcopy(dataset_config)
            temp_config.dataset_path = original_path  # Root path contains A/ and Annotations/
            
            # For inference, we need to handle the path structure differently
            # The inference structure is: /path/A/ and /path/Annotations/
            # But CustomAlignedDataset expects: /path/{stage}/A/ and /path/{stage}/B/
            
            # We'll initialize normally but override the paths after
            super().__init__(temp_config, stage)
            
            # Override the paths for inference mode
            from datasets.base import ImagePathDataset
            baseline_paths = get_image_paths_from_dir(os.path.join(original_path, 'A'))
            
            # Replace imgs_cond with baseline images (A images)
            force_grayscale = (getattr(dataset_config, 'channels', 3) == 1)
            self.imgs_cond = ImagePathDataset(baseline_paths, self.image_size, 
                                            flip=self.flip, to_normal=self.to_normal,
                                            force_grayscale=force_grayscale)
            
            # We don't have follow-up images in inference mode, but keep imgs_ori for compatibility
            # Set it to the same as baseline for now (won't be used in inference mode)
            self.imgs_ori = self.imgs_cond
            
            # Load mask paths from root level
            mask_path = os.path.join(original_path, 'Annotations')
            self.mask_paths = get_image_paths_from_dir(mask_path)
            
            print(f"Loaded {len(self.mask_paths)} baseline+mask pairs for {stage} stage (inference mode)")
            print(f"Baseline path: {os.path.join(original_path, 'A')}")
            print(f"Mask path: {mask_path}")
            
        else:
            # Training mode: standard initialization
            super().__init__(dataset_config, stage)
            
            # Load mask paths from stage subdirectory
            mask_path = os.path.join(dataset_config.dataset_path, f'{stage}/Annotations')
            self.mask_paths = get_image_paths_from_dir(mask_path)
            
            print(f"Loaded {len(self.mask_paths)} masks for {stage} stage (training mode)")
        
        # Verify data integrity
        assert len(self.mask_paths) == len(self.imgs_cond), \
            f"Number of masks ({len(self.mask_paths)}) doesn't match number of baseline images ({len(self.imgs_cond)})"

    def __getitem__(self, i):
        if self.inference_mode:
            # Inference mode: return doublet (baseline, mask)
            # Get baseline image from parent class - use imgs_cond (A images)
            (follow_up_img, follow_up_name), (baseline_img, baseline_name) = super().__getitem__(i)
            
            # Load corresponding mask
            mask_path = self.mask_paths[i]
            from datasets.base import ImagePathDataset
            
            # Create a temporary dataset for this single mask to reuse loading logic
            mask_dataset = ImagePathDataset([mask_path], self.image_size, flip=False, to_normal=self.to_normal, force_grayscale=True)
            mask_img, mask_name = mask_dataset[0]
            
            # Return doublet: (baseline, mask) for inference
            return (baseline_img, baseline_name), (mask_img, mask_name)
            
        else:
            # Training mode: return triplet (follow_up, baseline, mask)
            # Get original pair from parent class
            original_pair = super().__getitem__(i)
            # CustomAlignedDataset returns (imgs_ori, imgs_cond) = (B, A) = (follow-up, baseline)
            # This is CORRECT for BBDM: ori=target to generate, cond=starting point
            (follow_up_img, follow_up_name), (baseline_img, baseline_name) = original_pair
            
            # Load corresponding mask using the same ImagePathDataset approach
            mask_path = self.mask_paths[i]
            from datasets.base import ImagePathDataset
            
            # Create a temporary dataset for this single mask to reuse loading logic
            mask_dataset = ImagePathDataset([mask_path], self.image_size, flip=False, to_normal=self.to_normal, force_grayscale=True)
            mask_img, mask_name = mask_dataset[0]
            
            # Return triplet with names aligned with BBDM convention: (follow_up, baseline, mask)
            # follow_up = x0 (target), baseline = y (condition), mask = context
            return (follow_up_img, follow_up_name), (baseline_img, baseline_name), (mask_img, mask_name)
