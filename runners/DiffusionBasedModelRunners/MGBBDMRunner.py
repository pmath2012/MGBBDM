import os
import torch
from runners.DiffusionBasedModelRunners.BBDMRunner import BBDMRunner
from runners.utils import make_dir, weights_init
from Register import Registers


@Registers.runners.register_with_name('MGBBDMRunner')
class MGBBDMRunner(BBDMRunner):
    """
    Mask-Guided Brownian Bridge Diffusion Model Runner.
    Inherits from BBDMRunner and handles doublet format: (stacked_input, target)
    """
    def __init__(self, config):
        super().__init__(config)

    def initialize_model(self, config):
        if config.model.model_type == "MaskGuidedBrownianBridge":
            from model.BrownianBridge.MaskGuidedBrownianBridgeModel import MaskGuidedBrownianBridgeModel
            bbdmnet = MaskGuidedBrownianBridgeModel(config.model).to(config.training.device[0])
        elif config.model.model_type == "BBDM":
            from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
            bbdmnet = BrownianBridgeModel(config.model).to(config.training.device[0])
        elif config.model.model_type == "LBBDM":
            from model.BrownianBridge.LatentBrownianBridgeModel import LatentBrownianBridgeModel
            bbdmnet = LatentBrownianBridgeModel(config.model).to(config.training.device[0])
        else:
            raise NotImplementedError
        bbdmnet.apply(weights_init)
        return bbdmnet

    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        """
        Override loss_fn to handle triplet format: (baseline, follow_up, mask)
        Uses mask as conditioning context for the BBDM forward pass
        """
        # Unpack triplet format
        baseline, follow_up, mask = batch
        baseline = baseline.to(self.config.training.device[0])
        follow_up = follow_up.to(self.config.training.device[0])
        mask = mask.to(self.config.training.device[0])

        # Call model forward with mask as conditioning context
        loss, additional_info = net(baseline, follow_up, context=mask)
        
        if write and self.is_main_process:
            self.writer.add_scalar(f'loss/{stage}', loss, step)
            if additional_info.__contains__('mask_loss'):
                self.writer.add_scalar(f'mask_loss/{stage}', additional_info['mask_loss'], step)
            if additional_info.__contains__('total_loss'):
                self.writer.add_scalar(f'total_loss/{stage}', additional_info['total_loss'], step)
            if additional_info.__contains__('lambda_seg'):
                self.writer.add_scalar(f'lambda_seg/{stage}', additional_info['lambda_seg'], step)
            if additional_info.__contains__('lambda_recon'):
                self.writer.add_scalar(f'lambda_recon/{stage}', additional_info['lambda_recon'], step)
        
        return loss

    @torch.no_grad()
    def sample(self, net, batch, sample_path, stage='train'):
        """
        Override sample to handle triplet format and visualize conditioning.
        """
        sample_path = make_dir(os.path.join(sample_path, f'{stage}_sample'))
        
        # Unpack triplet format
        baseline, target, mask = batch
        baseline = baseline.to(self.config.training.device[0])
        target = target.to(self.config.training.device[0])
        mask = mask.to(self.config.training.device[0])
        
        batch_size = baseline.shape[0] if baseline.shape[0] < 4 else 4
        
        # Limit batch size for visualization
        baseline = baseline[0:batch_size]
        mask = mask[0:batch_size]
        target = target[0:batch_size]
        
        grid_size = 4
        
        # Generate sample with mask conditioning
        sample = net.sample(baseline, context=mask, clip_denoised=self.config.testing.clip_denoised).to('cpu')
        
        # Save images
        from runners.utils import get_image_grid, save_single_image
        from PIL import Image
        
        # Baseline
        image_grid = get_image_grid(baseline.to('cpu'), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, 'baseline.png'))
        if stage != 'test':
            self.writer.add_image(f'{stage}_baseline', image_grid, self.global_step, dataformats='HWC')
        
        # Mask
        image_grid = get_image_grid(mask.to('cpu'), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, 'mask.png'))
        if stage != 'test':
            self.writer.add_image(f'{stage}_mask', image_grid, self.global_step, dataformats='HWC')
        
        # Target (ground truth)
        image_grid = get_image_grid(target.to('cpu'), grid_size, to_normal=self.config.data.dataset_config.to_normal)
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, 'target.png'))
        if stage != 'test':
            self.writer.add_image(f'{stage}_target', image_grid, self.global_step, dataformats='HWC')
        
        # Generated sample
        image_grid = get_image_grid(sample, grid_size, to_normal=self.config.data.dataset_config.to_normal)
        im = Image.fromarray(image_grid)
        im.save(os.path.join(sample_path, 'generated.png'))
        if stage != 'test':
            self.writer.add_image(f'{stage}_generated', image_grid, self.global_step, dataformats='HWC')

    @torch.no_grad()
    def sample_to_eval(self, net, test_loader, sample_path):
        """
        Override sample_to_eval to handle doublet format for evaluation.
        """
        baseline_path = make_dir(os.path.join(sample_path, f'baseline'))
        mask_path = make_dir(os.path.join(sample_path, f'mask'))
        target_path = make_dir(os.path.join(sample_path, 'target'))
        result_path = make_dir(os.path.join(sample_path, str(self.config.model.BB.params.sample_step)))

        from tqdm.autonotebook import tqdm
        from runners.utils import save_single_image
        
        pbar = tqdm(test_loader, total=len(test_loader), smoothing=0.01)
        batch_size = self.config.data.test.batch_size
        to_normal = self.config.data.dataset_config.to_normal
        sample_num = self.config.testing.sample_num
        
        for test_batch in pbar:
            # Unpack triplet format
            baseline, target, mask = test_batch
            baseline = baseline.to(self.config.training.device[0])
            target = target.to(self.config.training.device[0])
            mask = mask.to(self.config.training.device[0])

            for j in range(sample_num):
                sample = net.sample(baseline, context=mask, clip_denoised=False)
                
                for i in range(batch_size):
                    baseline_img = baseline[i]
                    mask_img = mask[i]
                    target_img = target[i]
                    result_img = sample[i]
                    
                    if j == 0:
                        save_single_image(baseline_img, baseline_path, f'baseline_{i}.png', to_normal=to_normal)
                        save_single_image(mask_img, mask_path, f'mask_{i}.png', to_normal=to_normal)
                        save_single_image(target_img, target_path, f'target_{i}.png', to_normal=to_normal)
                    
                    if sample_num > 1:
                        result_path_i = make_dir(os.path.join(result_path, f'sample_{i}'))
                        save_single_image(result_img, result_path_i, f'output_{j}.png', to_normal=to_normal)
                    else:
                        save_single_image(result_img, result_path, f'result_{i}.png', to_normal=to_normal)
