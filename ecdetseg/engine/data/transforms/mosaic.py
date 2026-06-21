"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import math
import os
import random

import cv2
import numpy as np
import torch
import torchvision.transforms.v2.functional as F
from PIL import Image

from ...core import register
from .._misc import convert_to_tv_tensor


def _bbox_ioa(box: torch.Tensor, boxes: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=box.dtype, device=box.device)
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    boxes_area = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0) + eps
    return inter / boxes_area


def _gaussian_mask(h: int, w: int) -> Image.Image:
    if h <= 1 or w <= 1:
        return Image.new('L', (w, h), color=255)
    yy = torch.linspace(-1.0, 1.0, steps=h)
    xx = torch.linspace(-1.0, 1.0, steps=w)
    y2 = yy[:, None].pow(2)
    x2 = xx[None, :].pow(2)
    sigma2 = 0.25
    m = torch.exp(-(x2 + y2) / (2.0 * sigma2))
    m = m / (m.max() + 1e-6)
    m = (m * 255.0).clamp(0, 255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(m, mode='L')


def _copy_paste_v3(image: Image.Image, target: dict, cp_type: float, p: float = 0.9, ioa_th: float = 0.3, margin: float = 0.5) -> Image.Image:
    if cp_type <= 0:
        return image
    if 'boxes' not in target or 'labels' not in target:
        return image
    boxes = torch.as_tensor(target['boxes'])
    labels = torch.as_tensor(target['labels'])
    domains = None
    if 'domain_per_box' in target:
        domains = torch.as_tensor(target['domain_per_box'])
    if boxes.numel() == 0 or boxes.shape[0] <= 1:
        return image

    boxes = boxes.detach().cpu()
    labels = labels.detach().cpu()
    if domains is not None:
        domains = domains.detach().cpu()
    uniq = torch.unique(labels)
    for cls in uniq.tolist():
        idx = torch.where(labels == cls)[0]
        m = int(idx.numel())
        if m <= 1:
            continue
        times = int(m * p) + 6
        for _ in range(times):
            if domains is not None and domains.numel() == labels.numel():
                idx0 = idx[domains[idx] == 0]
                idx1 = idx[domains[idx] == 1]
                if idx0.numel() and idx1.numel():
                    a = int(random.choice(idx0.tolist()))
                    b = int(random.choice(idx1.tolist()))
                else:
                    a, b = random.sample(idx.tolist(), 2)
            else:
                a, b = random.sample(idx.tolist(), 2)
            box1 = boxes[a].clone()
            box2 = boxes[b].clone()
            w1 = float((box1[2] - box1[0]).clamp(min=0).item())
            h1 = float((box1[3] - box1[1]).clamp(min=0).item())
            w2 = float((box2[2] - box2[0]).clamp(min=0).item())
            h2 = float((box2[3] - box2[1]).clamp(min=0).item())
            if w1 <= 1 or h1 <= 1 or w2 <= 1 or h2 <= 1:
                continue
            alpha = (w1 / (h1 + 1e-6)) / ((w2 / (h2 + 1e-6)) + 1e-6)
            if alpha < 1 - margin or alpha > 1 + margin:
                continue

            others1 = torch.cat([boxes[idx[idx != a]]], dim=0) if m > 2 else boxes.new_zeros((0, 4))
            others2 = torch.cat([boxes[idx[idx != b]]], dim=0) if m > 2 else boxes.new_zeros((0, 4))
            ioa1 = _bbox_ioa(box1, others1) if others1.numel() else torch.zeros((0,))
            ioa2 = _bbox_ioa(box2, others2) if others2.numel() else torch.zeros((0,))
            if (ioa1.numel() and float(ioa1.max().item()) >= ioa_th) or (ioa2.numel() and float(ioa2.max().item()) >= ioa_th):
                continue

            x1a, y1a, x1b, y1b = [int(round(v)) for v in box1.tolist()]
            x2a, y2a, x2b, y2b = [int(round(v)) for v in box2.tolist()]
            if x1b <= x1a or y1b <= y1a or x2b <= x2a or y2b <= y2a:
                continue

            patch1 = image.crop((x1a, y1a, x1b, y1b))
            patch2 = image.crop((x2a, y2a, x2b, y2b))
            patch1r = patch1.resize((x2b - x2a, y2b - y2a), resample=Image.BILINEAR)
            patch2r = patch2.resize((x1b - x1a, y1b - y1a), resample=Image.BILINEAR)

            if 0 < cp_type < 1:
                image.paste(patch2r, (x1a, y1a))
                image.paste(patch1r, (x2a, y2a))
            elif 1 < cp_type < 2:
                r1 = image.crop((x1a, y1a, x1b, y1b))
                r2 = image.crop((x2a, y2a, x2b, y2b))
                m1 = _gaussian_mask(y1b - y1a, x1b - x1a)
                m2 = _gaussian_mask(y2b - y2a, x2b - x2a)
                image.paste(Image.composite(patch2r, r1, m1), (x1a, y1a))
                image.paste(Image.composite(patch1r, r2, m2), (x2a, y2a))
            elif 2 < cp_type < 3.0:
                r = random.betavariate(8.0, 8.0)
                r1 = image.crop((x1a, y1a, x1b, y1b))
                r2 = image.crop((x2a, y2a, x2b, y2b))
                image.paste(Image.blend(r1, patch2r, alpha=r), (x1a, y1a))
                image.paste(Image.blend(r2, patch1r, alpha=r), (x2a, y2a))

    return image


@register()
class Mosaic(torch.nn.Module):
    """
    Applies Mosaic augmentation to a batch of images. Combines four randomly selected images
    into a single composite image with randomized transformations.
    """

    def __init__(
        self,
        output_size=320,
        max_size=None,
        rotation_range=0,
        translation_range=(0.1, 0.1),
        scaling_range=(0.5, 1.5),
        fill_value=114,
        max_cached_images=50,
        random_pop=True,
        copy_paste_prob: float = 0.0,
        copy_paste_type: float = 0.0,
        copy_paste_p: float = 0.9,
        shear_range: float = 0.0,
        perspective: float = 0.0,
        save_mixed_dir: str | None = None,
        save_mixed_max: int = 2000,
        save_mixed_format: str = 'jpg',
        save_mixed_quality: int = 90,
    ) -> None:
        """
        Args:
            output_size (int): Target size for resizing individual images.
            rotation_range (float): Range of rotation in degrees for affine transformation.
            translation_range (tuple): Range of translation for affine transformation.
            scaling_range (tuple): Range of scaling factors for affine transformation.
            probability (float): Probability of applying the Mosaic augmentation.
            fill_value (int): Fill value for padding or affine transformations.
            max_cached_images (int): The maximum length of the cache.
            random_pop (bool): Whether to randomly pop a result from the cache.
        """
        super().__init__()
        self.mosaic_cache = []
        self.max_cached_images = max_cached_images
        self.random_pop = random_pop
        self.output_size = int(output_size)
        self.max_size = max_size
        self.fill_value = int(fill_value)
        self.mosaic_border = (-self.output_size // 2, -self.output_size // 2)
        self.rotation_range = float(rotation_range)
        if isinstance(translation_range, (list, tuple)) and len(translation_range) == 2:
            self.translation_range = (float(translation_range[0]), float(translation_range[1]))
        else:
            t = float(translation_range)
            self.translation_range = (t, t)
        if isinstance(scaling_range, (list, tuple)) and len(scaling_range) == 2:
            self.scaling_range = (float(scaling_range[0]), float(scaling_range[1]))
        else:
            s = float(scaling_range)
            self.scaling_range = (1.0 - s, 1.0 + s)
        self.shear_range = float(shear_range)
        self.perspective = float(perspective)
        self.copy_paste_prob = float(copy_paste_prob)
        self.copy_paste_type = float(copy_paste_type)
        self.copy_paste_p = float(copy_paste_p)
        self.save_mixed_dir = str(save_mixed_dir) if save_mixed_dir is not None else None
        self.save_mixed_max = int(save_mixed_max)
        self.save_mixed_format = str(save_mixed_format).lstrip('.').lower()
        self.save_mixed_quality = int(save_mixed_quality)
        self._save_count = 0
        self.epoch = -1

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    @staticmethod
    def _to_int_scalar(v):
        if v is None:
            return None
        if torch.is_tensor(v):
            if v.numel() == 0:
                return None
            return int(v.flatten()[0].item())
        return int(v)

    def _resolve_save_dir(self) -> str | None:
        if self.save_mixed_dir is None:
            return None
        if self.save_mixed_dir.lower() == 'auto':
            base = os.environ.get('EDGECRAFTER_OUTPUT_DIR') or os.environ.get('ECDETSEG_OUTPUT_DIR')
            if base:
                return os.path.join(base, 'mixed_mosaic')
            return os.path.join('outputs', 'mixed_mosaic')
        return self.save_mixed_dir

    def _maybe_save_mixed_mosaic(self, mosaic_image: Image.Image, mosaic_samples: list[dict]):
        if self.save_mixed_dir is None:
            return
        if self._save_count >= self.save_mixed_max:
            return
        if int(os.environ.get('RANK', '0')) != 0:
            return

        domains = set()
        idxs = []
        for s in mosaic_samples:
            t = s.get('labels', {})
            d = self._to_int_scalar(t.get('domain'))
            if d is not None:
                domains.add(d)
            idx_val = self._to_int_scalar(t.get('idx'))
            if idx_val is not None:
                idxs.append(str(idx_val))

        if not (0 in domains and 1 in domains):
            return

        out_dir = self._resolve_save_dir()
        if out_dir is None:
            return
        os.makedirs(out_dir, exist_ok=True)

        pid = os.getpid()
        epoch = int(getattr(self, 'epoch', -1))
        idx_part = '_'.join(idxs[:4]) if idxs else 'na'
        filename = f'mosaic_mixed_e{epoch:03d}_pid{pid}_{self._save_count:06d}_idx_{idx_part}.{self.save_mixed_format}'
        out_path = os.path.join(out_dir, filename)

        if not isinstance(mosaic_image, Image.Image):
            mosaic_image = F.to_pil_image(mosaic_image)
        if self.save_mixed_format in {'jpg', 'jpeg'}:
            mosaic_image.save(out_path, quality=self.save_mixed_quality)
        else:
            mosaic_image.save(out_path)
        self._save_count += 1

    def _resize_long_side(self, image: Image.Image, target: dict) -> tuple[Image.Image, dict]:
        w0, h0 = image.size
        s = float(self.output_size)
        r = s / float(max(h0, w0)) if max(h0, w0) > 0 else 1.0
        w = max(1, int(round(w0 * r)))
        h = max(1, int(round(h0 * r)))
        image = image.resize((w, h), resample=Image.BILINEAR)
        out = dict(target)
        if 'boxes' in out and torch.as_tensor(out['boxes']).numel():
            b = torch.as_tensor(out['boxes']).to(torch.float32) * r
            out['boxes'] = b
        if 'area' in out and torch.as_tensor(out['area']).numel():
            a = torch.as_tensor(out['area']).to(torch.float32) * (r * r)
            out['area'] = a
        out['orig_size'] = torch.as_tensor([h, w])
        return image, out

    @staticmethod
    def _box_candidates(box1: np.ndarray, box2: np.ndarray, wh_thr: float = 2.0, ar_thr: float = 20.0, area_thr: float = 0.1, eps: float = 1e-16) -> np.ndarray:
        w1, h1 = box1[2] - box1[0], box1[3] - box1[1]
        w2, h2 = box2[2] - box2[0], box2[3] - box2[1]
        ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
        return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)

    def _random_perspective(self, image: Image.Image, target: dict) -> tuple[Image.Image, dict]:
        img = np.asarray(image)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        h, w = img.shape[:2]
        border = self.mosaic_border
        height = h + border[0] * 2
        width = w + border[1] * 2

        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -w / 2
        C[1, 2] = -h / 2

        P = np.eye(3, dtype=np.float32)
        if self.perspective:
            P[2, 0] = random.uniform(-self.perspective, self.perspective)
            P[2, 1] = random.uniform(-self.perspective, self.perspective)

        R = np.eye(3, dtype=np.float32)
        a = random.uniform(-self.rotation_range, self.rotation_range)
        s = random.uniform(self.scaling_range[0], self.scaling_range[1])
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

        S = np.eye(3, dtype=np.float32)
        if self.shear_range:
            S[0, 1] = math.tan(random.uniform(-self.shear_range, self.shear_range) * math.pi / 180)
            S[1, 0] = math.tan(random.uniform(-self.shear_range, self.shear_range) * math.pi / 180)

        Tm = np.eye(3, dtype=np.float32)
        tx, ty = self.translation_range
        Tm[0, 2] = random.uniform(0.5 - tx, 0.5 + tx) * width
        Tm[1, 2] = random.uniform(0.5 - ty, 0.5 + ty) * height

        M = Tm @ S @ R @ P @ C

        if self.perspective:
            img = cv2.warpPerspective(img, M, dsize=(width, height), borderValue=(self.fill_value, self.fill_value, self.fill_value))
        else:
            img = cv2.warpAffine(img, M[:2], dsize=(width, height), borderValue=(self.fill_value, self.fill_value, self.fill_value))

        out = dict(target)
        boxes = torch.as_tensor(out.get('boxes', torch.zeros((0, 4)))).to(torch.float32)
        labels = torch.as_tensor(out.get('labels', torch.zeros((0,), dtype=torch.int64)))
        if boxes.numel():
            xy = boxes.detach().cpu().numpy().copy()
            n = xy.shape[0]
            corners = np.ones((n * 4, 3), dtype=np.float32)
            corners[:, :2] = xy[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
            corners = corners @ M.T
            if self.perspective:
                corners[:, 0] /= corners[:, 2]
                corners[:, 1] /= corners[:, 2]
            corners = corners[:, :2].reshape(n, 8)
            x = corners[:, [0, 2, 4, 6]]
            y = corners[:, [1, 3, 5, 7]]
            new = np.concatenate((x.min(1), y.min(1), x.max(1), y.max(1))).reshape(4, n).T
            new[:, [0, 2]] = new[:, [0, 2]].clip(0, width)
            new[:, [1, 3]] = new[:, [1, 3]].clip(0, height)

            cand = self._box_candidates(xy.T, new.T)
            if cand.any():
                out['boxes'] = torch.from_numpy(new[cand]).to(dtype=boxes.dtype, device=boxes.device)
                out['labels'] = labels[cand].to(device=labels.device)
                if 'area' in out:
                    bb = out['boxes']
                    out['area'] = ((bb[:, 2] - bb[:, 0]).clamp(min=0) * (bb[:, 3] - bb[:, 1]).clamp(min=0)).to(torch.as_tensor(out['area']).dtype)
                if 'iscrowd' in out:
                    out['iscrowd'] = torch.as_tensor(out['iscrowd'])[cand]
                if 'masks' in out:
                    out.pop('masks', None)
            else:
                out['boxes'] = boxes.new_zeros((0, 4))
                out['labels'] = labels.new_zeros((0,), dtype=labels.dtype)
                if 'area' in out:
                    out['area'] = torch.as_tensor(out['area']).new_zeros((0,))
                if 'iscrowd' in out:
                    out['iscrowd'] = torch.as_tensor(out['iscrowd']).new_zeros((0,))
                if 'masks' in out:
                    out.pop('masks', None)

        out['orig_size'] = torch.as_tensor([height, width])
        return Image.fromarray(img), out

    def load_samples_from_cache(self, image, target, cache):
        image, target = self._resize_long_side(image, target)
        cache.append(dict(img=image, labels=target))

        if len(cache) > self.max_cached_images:
            if self.random_pop:
                index = random.randint(0, len(cache) - 2)  # do not remove last image
            else:
                index = 0
            cache.pop(index)
        sample_indices = random.choices(range(len(cache)), k=3)
        mosaic_samples = [dict(img=cache[idx]["img"].copy(), labels=self._clone(cache[idx]["labels"])) for idx in
                          sample_indices]  # sample 3 images
        mosaic_samples = [dict(img=image.copy(), labels=self._clone(target))] + mosaic_samples

        get_size_func = F.get_size if hasattr(F, "get_size") else F.get_spatial_size
        sizes = [get_size_func(mosaic_samples[idx]["img"]) for idx in range(4)]
        max_height = max(size[0] for size in sizes)
        max_width = max(size[1] for size in sizes)

        return mosaic_samples, max_height, max_width

    def create_mosaic_from_cache(self, mosaic_samples):
        s = self.output_size
        xc = int(random.uniform(-self.mosaic_border[0], 2 * s + self.mosaic_border[0]))
        yc = int(random.uniform(-self.mosaic_border[1], 2 * s + self.mosaic_border[1]))
        merged_image = Image.new(mode=mosaic_samples[0]["img"].mode, size=(s * 2, s * 2), color=self.fill_value)

        t0 = mosaic_samples[0]["labels"]
        area_dtype = torch.as_tensor(t0.get('area', torch.zeros((0,), dtype=torch.float32))).dtype
        iscrowd_dtype = torch.as_tensor(t0.get('iscrowd', torch.zeros((0,), dtype=torch.int64))).dtype

        merged_boxes = []
        merged_labels = []
        merged_domain_per_box = []
        merged_area = []
        merged_iscrowd = []
        merged_masks = []
        masks_present = False

        for i, sample in enumerate(mosaic_samples):
            img = sample["img"]
            t = sample["labels"]
            w, h = img.size

            if i == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

            crop = img.crop((x1b, y1b, x2b, y2b))
            merged_image.paste(crop, (x1a, y1a))

            if 'boxes' in t and 'labels' in t and torch.as_tensor(t['boxes']).numel():
                boxes = torch.as_tensor(t['boxes']).clone()
                padw = x1a - x1b
                padh = y1a - y1b
                boxes[:, [0, 2]] += float(padw)
                boxes[:, [1, 3]] += float(padh)
                boxes[:, 0::2].clamp_(0, s * 2)
                boxes[:, 1::2].clamp_(0, s * 2)
                keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
                boxes = boxes[keep]
                labels = torch.as_tensor(t['labels'])[keep]
                if boxes.numel():
                    merged_boxes.append(boxes)
                    merged_labels.append(labels)
                    d = t.get('domain')
                    if d is not None:
                        di = int(torch.as_tensor(d).flatten()[0].item())
                        merged_domain_per_box.append(torch.full((boxes.shape[0],), di, dtype=torch.int64))
                    if 'area' in t:
                        merged_area.append(torch.as_tensor(t['area'])[keep])
                    if 'iscrowd' in t:
                        merged_iscrowd.append(torch.as_tensor(t['iscrowd'])[keep])
                    if 'masks' in t:
                        masks_present = True
                        masks = torch.as_tensor(t['masks'])[keep]
                        crop_h = int(y2b - y1b)
                        crop_w = int(x2b - x1b)
                        if masks.numel() and crop_h > 0 and crop_w > 0:
                            m_crop = masks[:, int(y1b):int(y2b), int(x1b):int(x2b)]
                            full = torch.zeros((masks.shape[0], s * 2, s * 2), dtype=masks.dtype, device=masks.device)
                            full[:, int(y1a):int(y1a) + crop_h, int(x1a):int(x1a) + crop_w] = m_crop
                            merged_masks.append(full)

        if merged_boxes:
            boxes_out = torch.cat(merged_boxes, dim=0)
            labels_out = torch.cat(merged_labels, dim=0)
        else:
            boxes_out = torch.zeros((0, 4), dtype=torch.float32)
            labels_out = torch.zeros((0,), dtype=torch.int64)
        if merged_domain_per_box:
            domain_out = torch.cat(merged_domain_per_box, dim=0)
        else:
            domain_out = torch.zeros((labels_out.shape[0],), dtype=torch.int64)

        merged_target = {
            'boxes': boxes_out,
            'labels': labels_out,
            'domain_per_box': domain_out,
            'image_id': t0.get('image_id', torch.tensor([-1])),
            'idx': t0.get('idx', torch.tensor([-1])),
            'orig_size': torch.as_tensor([s * 2, s * 2]),
        }
        if merged_area:
            merged_target['area'] = torch.cat(merged_area, dim=0)
        else:
            if boxes_out.numel():
                merged_target['area'] = ((boxes_out[:, 2] - boxes_out[:, 0]).clamp(min=0) *
                                        (boxes_out[:, 3] - boxes_out[:, 1]).clamp(min=0)).to(area_dtype)
            else:
                merged_target['area'] = torch.zeros((0,), dtype=area_dtype)

        if merged_iscrowd:
            merged_target['iscrowd'] = torch.cat(merged_iscrowd, dim=0)
        else:
            merged_target['iscrowd'] = torch.zeros((boxes_out.shape[0],), dtype=iscrowd_dtype) if boxes_out.numel() else torch.zeros((0,), dtype=iscrowd_dtype)
        if masks_present:
            if merged_masks:
                merged_target['masks'] = torch.cat(merged_masks, dim=0)
            else:
                merged_target['masks'] = torch.zeros((0, s * 2, s * 2), dtype=torch.bool)

        return merged_image, merged_target

    @staticmethod
    def _clone(tensor_dict):
        return {key: value.clone() for (key, value) in tensor_dict.items()}

    def forward(self, *inputs):
        if len(inputs) == 1:
            inputs = inputs[0]
        image, target = inputs

        mosaic_samples, _, _ = self.load_samples_from_cache(image, target, self.mosaic_cache)
        mosaic_image, mosaic_target = self.create_mosaic_from_cache(mosaic_samples)

        if self.copy_paste_prob > 0 and random.random() < self.copy_paste_prob:
            mosaic_image = _copy_paste_v3(mosaic_image, mosaic_target, cp_type=self.copy_paste_type, p=self.copy_paste_p)

        self._maybe_save_mixed_mosaic(mosaic_image, mosaic_samples)

        if 'masks' not in mosaic_target:
            mosaic_image, mosaic_target = self._random_perspective(mosaic_image, mosaic_target)


        if 'boxes' in mosaic_target:
            mosaic_target['boxes'] = convert_to_tv_tensor(
                mosaic_target['boxes'],
                'boxes',
                box_format='xyxy',
                spatial_size=mosaic_image.size[::-1],
            )
        if 'masks' in mosaic_target:
            mosaic_target['masks'] = convert_to_tv_tensor(mosaic_target['masks'], 'masks')
        return mosaic_image, mosaic_target
