"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register

__all__ = ['ECDet', 'ECSeg']


class _ECBase(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder']

    def __init__(self, backbone: nn.Module, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.decoder = decoder

    def forward_features(self, x):
        x = self.backbone(x)
        x = self.encoder(x)
        return x

    def deploy(self):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self


@register()
class ECDet(_ECBase):
    __inject__ = ['backbone', 'encoder', 'decoder']

    def __init__(self, backbone: nn.Module, encoder: nn.Module, decoder: nn.Module, use_dfanet: bool = False, alignment_type: str = 'none', fft_crop_ratio: float = 0.125):
        super().__init__(backbone, encoder, decoder)
        self.use_dfanet = use_dfanet
        self.alignment_type = 'dfanet' if use_dfanet else alignment_type
        self.fft_crop_ratio = fft_crop_ratio

    def forward(self, x, targets=None):
        x = self.forward_features(x)
        outputs = self.decoder(x, targets)
        
        if self.alignment_type != 'none':
            domains = None
            if targets is not None:
                try:
                    domains = torch.cat([t.get('domain', torch.empty((0,), device=x[0].device, dtype=torch.int64)) for t in targets], dim=0)
                    if domains.numel() > 0:
                        domains = domains.to(device=x[0].device, dtype=torch.int64).flatten()
                    else:
                        domains = None
                except Exception:
                    domains = None

            # x is a list of multi-scale features, we compute alignment losses over all scales and average
            align_losses = []
            for feat in x:
                B2 = feat.shape[0]
                f_opt = None
                f_sar = None
                if domains is not None and domains.numel() == B2:
                    opt_idx = torch.where(domains == 0)[0]
                    sar_idx = torch.where(domains == 1)[0]
                    if opt_idx.numel() and sar_idx.numel():
                        f_opt = feat.index_select(0, opt_idx)
                        f_sar = feat.index_select(0, sar_idx)
                elif B2 % 2 == 0:
                    B = B2 // 2
                    f_opt = feat[:B]
                    f_sar = feat[B:]

                if f_opt is None or f_sar is None:
                    continue

                if self.alignment_type == 'dfanet':
                    mean_opt = f_opt.mean(dim=(0, 2, 3))
                    mean_sar = f_sar.mean(dim=(0, 2, 3))
                    mmd = torch.sum((mean_opt - mean_sar) ** 2)
                    cos_sim = F.cosine_similarity(mean_opt, mean_sar, dim=0)
                    dist_osd = mmd * torch.exp(1 - cos_sim)
                    align_losses.append(torch.sigmoid(dist_osd))
                elif self.alignment_type == 'sfba':
                    # Spatial Alignment Loss (L_SA)
                    mean_opt = f_opt.mean(dim=(0, 2, 3))
                    mean_sar = f_sar.mean(dim=(0, 2, 3))
                    mmd = torch.sum((mean_opt - mean_sar) ** 2)
                    cos_sim = F.cosine_similarity(mean_opt, mean_sar, dim=0)
                    l_sa = mmd * torch.exp(1 - cos_sim)
                    
                    # Frequency Alignment Loss (L_FA)
                    # Convert to FP32 for FFT to avoid cuFFT power-of-two restrictions in half precision
                    f_opt_fp32 = f_opt.float()
                    f_sar_fp32 = f_sar.float()
                    
                    fft_opt = torch.fft.fft2(f_opt_fp32, dim=(-2, -1), norm="forward")
                    fft_sar = torch.fft.fft2(f_sar_fp32, dim=(-2, -1), norm="forward")
                    
                    amp_opt = torch.fft.fftshift(torch.abs(fft_opt), dim=(-2, -1))
                    amp_sar = torch.fft.fftshift(torch.abs(fft_sar), dim=(-2, -1))
                    
                    H, W = amp_opt.shape[-2:]
                    h_crop, w_crop = int(H * self.fft_crop_ratio), int(W * self.fft_crop_ratio)
                    h_start, h_end = H // 2 - h_crop, H // 2 + h_crop
                    w_start, w_end = W // 2 - w_crop, W // 2 + w_crop
                    
                    low_amp_opt = amp_opt[..., h_start:h_end, w_start:w_end]
                    low_amp_sar = amp_sar[..., h_start:h_end, w_start:w_end]
                    
                    mean_low_amp_opt = low_amp_opt.mean(dim=(0, 2, 3))
                    mean_low_amp_sar = low_amp_sar.mean(dim=(0, 2, 3))
                    
                    # Convert back to original dtype for loss computation
                    l_fa = torch.sum((mean_low_amp_opt - mean_low_amp_sar) ** 2).to(f_opt.dtype)
                    
                    align_losses.append(torch.sigmoid(l_sa + l_fa))
            
            if len(align_losses) > 0:
                outputs['loss_dkl'] = sum(align_losses) / len(align_losses)
            else:
                outputs['loss_dkl'] = torch.tensor(0.0, device=x[0].device)

        return outputs


@register()
class ECSeg(_ECBase):

    def forward(self, x, targets=None):
        x = self.forward_features(x)
        spatial_feat = x[0]
        return self.decoder(x, targets, spatial_feat)
