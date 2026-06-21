"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE)
Copyright (c) 2024 D-FINE authors. All Rights Reserved.
"""
import os
import random
import math
from collections import defaultdict, deque
from copy import deepcopy
from functools import partial

import torch
import torch.nn.functional as F
import torch.utils.data as data
import torchvision
import torchvision.transforms.v2 as VT
from PIL import Image, ImageDraw
from torch.utils.data import default_collate
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2 import functional as VF

from ..core import register

torchvision.disable_beta_transforms_warning()


__all__ = [
    'DataLoader',
    'BaseCollateFunction',
    'BatchImageCollateFunction',
    'DualStreamCrossModalLoader',
    'batch_image_collate_fn'
]


def _cxcywh_to_xyxy_abs(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    x_c, y_c, bw, bh = boxes.unbind(-1)
    x1 = (x_c - bw / 2.0) * w
    y1 = (y_c - bh / 2.0) * h
    x2 = (x_c + bw / 2.0) * w
    y2 = (y_c + bh / 2.0) * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


def _xyxy_abs_to_cxcywh(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    x1, y1, x2, y2 = boxes.unbind(-1)
    x_c = (x1 + x2) / 2.0 / w
    y_c = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return torch.stack([x_c, y_c, bw, bh], dim=-1)


def _bbox_ioa_xyxy(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=box.dtype, device=box.device)
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    box_area = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    return inter / (box_area + 1e-6)


def _gaussian_alpha(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if h <= 1 or w <= 1:
        return torch.ones((1, h, w), device=device, dtype=dtype)
    yy = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
    xx = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
    y2 = yy[:, None].pow(2)
    x2 = xx[None, :].pow(2)
    sigma2 = 0.25
    alpha = torch.exp(-(x2 + y2) / (2.0 * sigma2))
    alpha = alpha / (alpha.max() + 1e-6)
    return alpha.unsqueeze(0)


def _copy_paste_one(
    dst_img: torch.Tensor,
    dst_tgt: dict,
    src_img: torch.Tensor,
    src_tgt: dict,
    ioa_thresh: float,
    max_tries: int,
    min_box_size: int,
) -> tuple[torch.Tensor, dict]:
    _, h, w = dst_img.shape
    if 'boxes' not in src_tgt or 'labels' not in src_tgt:
        return dst_img, dst_tgt
    if src_tgt['boxes'].numel() == 0:
        return dst_img, dst_tgt

    src_boxes_xyxy = _cxcywh_to_xyxy_abs(src_tgt['boxes'], h, w)
    src_labels = src_tgt['labels']

    areas = ((src_boxes_xyxy[:, 2] - src_boxes_xyxy[:, 0]).clamp(min=0) *
             (src_boxes_xyxy[:, 3] - src_boxes_xyxy[:, 1]).clamp(min=0))
    valid = areas >= float(min_box_size * min_box_size)
    if not valid.any():
        return dst_img, dst_tgt
    valid_idx = torch.where(valid)[0]
    src_sel = valid_idx[torch.randint(0, valid_idx.numel(), (1,)).item()]
    sbox = src_boxes_xyxy[src_sel]
    slabel = src_labels[src_sel:src_sel + 1]

    sx1, sy1, sx2, sy2 = sbox.round().to(torch.int64).tolist()
    sx1 = max(0, min(sx1, w - 1))
    sy1 = max(0, min(sy1, h - 1))
    sx2 = max(sx1 + 1, min(sx2, w))
    sy2 = max(sy1 + 1, min(sy2, h))

    patch = src_img[:, sy1:sy2, sx1:sx2]
    ph, pw = patch.shape[-2], patch.shape[-1]
    if ph < min_box_size or pw < min_box_size:
        return dst_img, dst_tgt

    if 'boxes' in dst_tgt and dst_tgt['boxes'].numel():
        dst_boxes_xyxy = _cxcywh_to_xyxy_abs(dst_tgt['boxes'], h, w)
    else:
        dst_boxes_xyxy = torch.zeros((0, 4), device=dst_img.device, dtype=dst_img.dtype)

    placed = False
    rx1 = ry1 = rx2 = ry2 = 0
    for _ in range(max_tries):
        rx1 = int(torch.randint(0, max(1, w - pw + 1), (1,)).item())
        ry1 = int(torch.randint(0, max(1, h - ph + 1), (1,)).item())
        rx2 = rx1 + pw
        ry2 = ry1 + ph
        cand = torch.tensor([rx1, ry1, rx2, ry2], device=dst_img.device, dtype=dst_img.dtype)
        if dst_boxes_xyxy.numel() == 0:
            placed = True
            break
        ioa = _bbox_ioa_xyxy(cand, dst_boxes_xyxy)
        if ioa.numel() == 0 or float(ioa.max().item()) <= ioa_thresh:
            placed = True
            break

    if not placed:
        return dst_img, dst_tgt

    alpha = _gaussian_alpha(ph, pw, device=dst_img.device, dtype=dst_img.dtype)
    dst_patch = dst_img[:, ry1:ry2, rx1:rx2]
    dst_img[:, ry1:ry2, rx1:rx2] = dst_patch.mul(1.0 - alpha).add(patch.mul(alpha))

    new_box = torch.tensor([[rx1, ry1, rx2, ry2]], device=dst_img.device, dtype=dst_img.dtype)
    new_box = _xyxy_abs_to_cxcywh(new_box, h, w)

    out_tgt = deepcopy(dst_tgt)
    if 'boxes' in out_tgt and out_tgt['boxes'].numel():
        out_tgt['boxes'] = torch.cat([out_tgt['boxes'], new_box.to(out_tgt['boxes'].dtype)], dim=0)
        out_tgt['labels'] = torch.cat([out_tgt['labels'], slabel.to(out_tgt['labels'].dtype)], dim=0)
    else:
        out_tgt['boxes'] = new_box.to(out_tgt.get('boxes', new_box).dtype if 'boxes' in out_tgt else new_box.dtype)
        out_tgt['labels'] = slabel.to(out_tgt.get('labels', slabel).dtype if 'labels' in out_tgt else slabel.dtype)

    if 'area' in out_tgt:
        new_area = torch.tensor([(pw * ph)], device=out_tgt['area'].device, dtype=out_tgt['area'].dtype)
        out_tgt['area'] = torch.cat([out_tgt['area'], new_area], dim=0)
    if 'iscrowd' in out_tgt:
        new_iscrowd = torch.zeros((1,), device=out_tgt['iscrowd'].device, dtype=out_tgt['iscrowd'].dtype)
        out_tgt['iscrowd'] = torch.cat([out_tgt['iscrowd'], new_iscrowd], dim=0)

    return dst_img, out_tgt


@register()
class DataLoader((getattr(data, 'DataLoader', object) if isinstance(getattr(data, 'DataLoader', object), type) else object)):
    __inject__ = ['dataset', 'collate_fn']

    def __repr__(self) -> str:
        format_string = self.__class__.__name__ + "("
        for n in ['dataset', 'batch_size', 'num_workers', 'drop_last', 'collate_fn']:
            format_string += "\n"
            format_string += "    {0}: {1}".format(n, getattr(self, n))
        format_string += "\n)"
        return format_string

    def set_epoch(self, epoch):
        self._epoch = epoch
        self.dataset.set_epoch(epoch)
        self.collate_fn.set_epoch(epoch)

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1

    @property
    def shuffle(self):
        return self._shuffle

    @shuffle.setter
    def shuffle(self, shuffle):
        assert isinstance(shuffle, bool), 'shuffle must be a boolean'
        self._shuffle = shuffle


@register()
class DualStreamCrossModalLoader(object):
    __inject__ = ['mixed_dataset', 'target_dataset', 'mixed_collate_fn', 'target_collate_fn']

    def __init__(
        self,
        mixed_dataset,
        target_dataset,
        mixed_collate_fn,
        target_collate_fn,
        batch_size: int = 16,
        target_ratio: float = 0.02,
        min_target_batch_size: int = 1,
        k_por: float = 0.8,
        num_workers: int = 4,
        drop_last: bool = True,
        pin_memory: bool = False,
        **kwargs,
    ) -> None:
        self.mixed_dataset = mixed_dataset
        self.target_dataset = target_dataset
        self.mixed_collate_fn = mixed_collate_fn
        self.target_collate_fn = target_collate_fn
        self.dataset = mixed_dataset
        self.collate_fn = mixed_collate_fn
        self.target_ratio = float(target_ratio)
        self.min_target_batch_size = int(min_target_batch_size)
        self.k_por = float(k_por)
        self.num_workers = int(num_workers)
        self.drop_last = bool(drop_last)
        self.pin_memory = bool(pin_memory)
        self.metric_type = kwargs.get('metric_type', 'mmd')
        self.lambda_sf = kwargs.get('lambda_sf', 1.0)

        total_bs = int(batch_size)
        self.batch_size = total_bs
        target_bs = int(math.ceil(total_bs * self.target_ratio)) if self.target_ratio > 0 else 0
        target_bs = max(self.min_target_batch_size, target_bs) if total_bs > 0 else 0
        target_bs = min(total_bs, target_bs) if total_bs > 0 else 0
        mixed_bs = max(1, total_bs - target_bs) if total_bs > 0 else 1
        if target_bs <= 0 and total_bs > 1:
            target_bs = 1
            mixed_bs = total_bs - 1

        self.mixed_batch_size = mixed_bs
        self.target_batch_size = target_bs

        self._shuffle = True
        self._epoch = -1

        self._mixed_loader = data.DataLoader(
            self.mixed_dataset,
            batch_size=self.mixed_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=self.drop_last,
            collate_fn=self.mixed_collate_fn,
            pin_memory=self.pin_memory,
        )
        self._target_loader = data.DataLoader(
            self.target_dataset,
            batch_size=self.target_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=self.drop_last,
            collate_fn=self.target_collate_fn,
            pin_memory=self.pin_memory,
        )

        class _SamplerProxy:
            def __init__(self, parent):
                self._parent = parent

            def set_epoch(self, epoch):
                if hasattr(self._parent._mixed_loader, 'sampler') and hasattr(self._parent._mixed_loader.sampler, 'set_epoch'):
                    self._parent._mixed_loader.sampler.set_epoch(epoch)
                if hasattr(self._parent._target_loader, 'sampler') and hasattr(self._parent._target_loader.sampler, 'set_epoch'):
                    self._parent._target_loader.sampler.set_epoch(epoch)

        self.sampler = _SamplerProxy(self)

    def __len__(self):
        return len(self._mixed_loader)

    def set_epoch(self, epoch):
        self._epoch = epoch
        if hasattr(self.mixed_dataset, 'set_epoch'):
            self.mixed_dataset.set_epoch(epoch)
        if hasattr(self.target_dataset, 'set_epoch'):
            self.target_dataset.set_epoch(epoch)
        if hasattr(self.mixed_collate_fn, 'set_epoch'):
            self.mixed_collate_fn.set_epoch(epoch)
        if hasattr(self.target_collate_fn, 'set_epoch'):
            self.target_collate_fn.set_epoch(epoch)

    @property
    def epoch(self):
        return self._epoch

    @property
    def shuffle(self):
        return self._shuffle

    @shuffle.setter
    def shuffle(self, shuffle):
        assert isinstance(shuffle, bool), 'shuffle must be a boolean'
        self._shuffle = shuffle

    def __iter__(self):
        mixed_iter = iter(self._mixed_loader)
        target_iter = iter(self._target_loader)
        for _ in range(len(self._mixed_loader)):
            mixed_batch = next(mixed_iter)
            try:
                target_batch = next(target_iter)
            except StopIteration:
                target_iter = iter(self._target_loader)
                target_batch = next(target_iter)
            yield mixed_batch, target_batch


@register()
def batch_image_collate_fn(items):
    """only batch image
    """
    return torch.cat([x[0].unsqueeze(0) for x in items], dim=0), [x[1] for x in items]


class BaseCollateFunction(object):
    def set_epoch(self, epoch):
        self._epoch = epoch

    @property
    def epoch(self):
        return self._epoch if hasattr(self, '_epoch') else -1

    def __call__(self, items):
        raise NotImplementedError('')


@register() 
class BatchImageCollateFunction(BaseCollateFunction):
    def __init__(
        self, 
        mixup_prob=0.0,
        mixup_epoch=0,
    ) -> None:
        super().__init__()
        self.mixup_prob, self.mixup_epoch = mixup_prob, mixup_epoch

    def apply_mixup(self, images, targets):
        """
        Applies Mixup augmentation to the batch if conditions are met.

        Args:
            images (torch.Tensor): Batch of images.
            targets (list[dict]): List of target dictionaries corresponding to images.

        Returns:
            tuple: Updated images and targets
        """
        if random.random() < self.mixup_prob and self.epoch < self.mixup_epoch:
            beta = float(random.betavariate(8.0, 8.0))

            # Mix images
            shifted = images.roll(shifts=1, dims=0)
            images = images.mul_(beta).add_(shifted.mul(1.0 - beta))

            # Prepare targets for Mixup
            shifted_targets = targets[-1:] + targets[:-1]
            updated_targets = deepcopy(targets)

            for i in range(len(targets)):
                # Combine boxes, labels, and areas from original and shifted targets
                updated_targets[i]['boxes'] = torch.cat([targets[i]['boxes'], shifted_targets[i]['boxes']], dim=0)
                updated_targets[i]['labels'] = torch.cat([targets[i]['labels'], shifted_targets[i]['labels']], dim=0)
                updated_targets[i]['area'] = torch.cat([targets[i]['area'], shifted_targets[i]['area']], dim=0)
                if 'masks' in targets[i]:
                    updated_targets[i]['masks'] = torch.cat([targets[i]['masks'], shifted_targets[i]['masks']], dim=0)

                # Add mixup ratio to targets
                updated_targets[i]['mixup'] = torch.tensor(
                    [beta] * len(targets[i]['labels']) + [1.0 - beta] * len(shifted_targets[i]['labels']), 
                    dtype=torch.float32
                    )
            targets = updated_targets
            
        return images, targets

    def prepare_batch(self, flat_items):
        processed_images = []
        processed_targets = []
        for x in flat_items:
            img = x[0]
            if isinstance(img, tuple) or isinstance(img, list):
                img = img[0]
            
            if hasattr(img, 'unsqueeze'):
                processed_images.append(img.unsqueeze(0))
            else:
                processed_images.append(img)
                
            processed_targets.append(x[1])
            
        images = torch.cat(processed_images, dim=0)
        targets = processed_targets

        return images, targets

    def __call__(self, items):
        flat_items = []
        for item in items:
            if isinstance(item, list) and len(item) == 2 and not isinstance(item[0], torch.Tensor):
                flat_items.extend(item)
            else:
                flat_items.append(item)

        images, targets = self.prepare_batch(flat_items)
        images, targets = self.apply_mixup(images, targets)

        return images, targets


@register()
class OSDAFSDBatchCollateFunction(BatchImageCollateFunction):
    def __init__(
        self,
        mixup_prob=0.0,
        mixup_epoch=0,
        target_ratio: float = 0.02,
        min_target_batch_size: int = 1,
        copy_paste_prob: float = 0.0,
        copy_paste_epoch: int = 0,
        copy_paste_mode: str = 'both',
        copy_paste_ioa_thresh: float = 0.3,
        copy_paste_max_tries: int = 50,
        copy_paste_min_box_size: int = 8,
    ) -> None:
        super().__init__(mixup_prob, mixup_epoch)
        self.target_ratio = float(target_ratio)
        self.min_target_batch_size = int(min_target_batch_size)
        self.copy_paste_prob = float(copy_paste_prob)
        self.copy_paste_epoch = int(copy_paste_epoch)
        self.copy_paste_mode = str(copy_paste_mode)
        self.copy_paste_ioa_thresh = float(copy_paste_ioa_thresh)
        self.copy_paste_max_tries = int(copy_paste_max_tries)
        self.copy_paste_min_box_size = int(copy_paste_min_box_size)

    def __call__(self, items):
        opt_items = []
        sar_items = []

        for item in items:
            if isinstance(item, list) and len(item) == 2:
                opt_items.append(item[0])
                sar_items.append(item[1])

        if not opt_items or not sar_items:
            # Fallback to standard batch processing
            flat_items = []
            for item in items:
                if isinstance(item, list) and len(item) == 2 and not isinstance(item[0], torch.Tensor):
                    flat_items.extend(item)
                else:
                    flat_items.append(item)
            return super().__call__(flat_items)
            
        if self.source_batch_size > 0 and self.target_batch_size > 0 and len(opt_items) >= self.source_batch_size and len(sar_items) >= self.target_batch_size:
            opt_sel = random.sample(range(len(opt_items)), k=self.source_batch_size)
            sar_sel = random.sample(range(len(sar_items)), k=self.target_batch_size)
            opt_items = [opt_items[i] for i in opt_sel]
            sar_items = [sar_items[i] for i in sar_sel]

        opt_images, opt_targets = self.prepare_batch(opt_items)
        sar_images, sar_targets = self.prepare_batch(sar_items)

        opt_images, opt_targets = self.apply_mixup(opt_images, opt_targets)
        sar_images, sar_targets = self.apply_mixup(sar_images, sar_targets)

        batch_size = opt_images.shape[0]
        target_bs = int(math.ceil(batch_size * self.target_ratio)) if self.target_ratio > 0 else 0
        target_bs = max(self.min_target_batch_size, target_bs)
        target_bs = min(batch_size, target_bs)
        source_bs = batch_size - target_bs
        if source_bs <= 0 and batch_size > 1:
            source_bs = 1
            target_bs = batch_size - 1

        if source_bs > 0 and source_bs < opt_images.shape[0]:
            idx = random.sample(range(opt_images.shape[0]), k=source_bs)
            opt_images = opt_images[idx]
            opt_targets = [opt_targets[i] for i in idx]
        if target_bs > 0 and target_bs < sar_images.shape[0]:
            idx = random.sample(range(sar_images.shape[0]), k=target_bs)
            sar_images = sar_images[idx]
            sar_targets = [sar_targets[i] for i in idx]

        if self.copy_paste_prob > 0 and self.epoch < self.copy_paste_epoch and random.random() < self.copy_paste_prob:
            if self.copy_paste_mode in ('t2s', 'both') and sar_images.shape[0] > 0:
                for i in range(opt_images.shape[0]):
                    j = random.randint(0, sar_images.shape[0] - 1)
                    opt_images[i], opt_targets[i] = _copy_paste_one(
                        opt_images[i],
                        opt_targets[i],
                        sar_images[j],
                        sar_targets[j],
                        ioa_thresh=self.copy_paste_ioa_thresh,
                        max_tries=self.copy_paste_max_tries,
                        min_box_size=self.copy_paste_min_box_size,
                    )
            if self.copy_paste_mode in ('s2t', 'both') and opt_images.shape[0] > 0:
                for j in range(sar_images.shape[0]):
                    i = random.randint(0, opt_images.shape[0] - 1)
                    sar_images[j], sar_targets[j] = _copy_paste_one(
                        sar_images[j],
                        sar_targets[j],
                        opt_images[i],
                        opt_targets[i],
                        ioa_thresh=self.copy_paste_ioa_thresh,
                        max_tries=self.copy_paste_max_tries,
                        min_box_size=self.copy_paste_min_box_size,
                    )

        # Return both batches separately. 
        # They will be processed by MMD filtering in the engine loop.
        # opt_images: [B, 3, H, W], sar_images: [B, 3, H, W]
        return (opt_images, opt_targets), (sar_images, sar_targets)
