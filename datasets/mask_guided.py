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
    Returns triplet: (baseline, follow_up, mask) - all single channel for conditioning approach.
    Inherits all normalizations and augmentations from the parent class.
    """
    def __init__(self, dataset_config, stage='train'):
        super().__init__(dataset_config, stage)
        
        # Load mask paths
        mask_path = os.path.join(dataset_config.dataset_path, f'{stage}/Annotations')
        self.mask_paths = get_image_paths_from_dir(mask_path)
        
        # Verify data integrity
        assert len(self.mask_paths) == len(self.imgs_ori), \
            f"Number of masks ({len(self.mask_paths)}) doesn't match number of images ({len(self.imgs_ori)})"
        
        print(f"Loaded {len(self.mask_paths)} masks for {stage} stage")

    def __getitem__(self, i):
        # Get original pair from parent class
        original_pair = super().__getitem__(i)
        # CustomAlignedDataset returns (imgs_ori, imgs_cond) = (B, A)
        # We want (baseline, follow_up) = (A, B), so we need to swap
        (follow_up_img, follow_up_name), (baseline_img, baseline_name) = original_pair
        
        # Load corresponding mask using the same ImagePathDataset approach
        mask_path = self.mask_paths[i]
        from datasets.base import ImagePathDataset
        
        # Create a temporary dataset for this single mask to reuse loading logic
        mask_dataset = ImagePathDataset([mask_path], self.image_size, flip=False, to_normal=self.to_normal)
        mask_img, mask_name = mask_dataset[0]
        
        # Return triplet: (baseline, follow_up, mask) - all single channel
        return baseline_img, follow_up_img, mask_img
