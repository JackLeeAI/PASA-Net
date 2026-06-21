"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from DETR (https://github.com/facebookresearch/detr/blob/main/engine.py)
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""


import math
import random
import sys
from typing import Iterable
from copy import deepcopy

import torch
from torch.cuda.amp.grad_scaler import GradScaler
from torch.utils.tensorboard import SummaryWriter

from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils
from ..optim import ModelEMA

def get_feature(img, model, restore_train: bool = True, return_map: bool = False):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        backbone = model.module.backbone if hasattr(model, 'module') else model.backbone
        features = backbone(img)
        feat = features[-1]
        img_feature = feat.mean(3).mean(2)
    if restore_train and was_training:
        model.train()
    if return_map:
        return img_feature, feat
    return img_feature

def MMD_distance(f_S, f_T, k):
    """
    f_S: target features [B1, C]
    f_T: source/mixed features [B2, C]
    k: top k samples to keep
    Returns: indices of top k samples in f_T with smallest MMD distance
    """
    f_T = f_T - f_S.mean(0)
    f_T = f_T.mul(f_T) 
    f_T = f_T.sum(dim=1)
    if f_T.shape[0] > k:
        T_topk = f_T.topk(k=k, largest=False)
    else: 
        return torch.arange(0, f_T.shape[0])
    return T_topk[1]

def OSD_distance(f_S, f_T, k):
    """
    f_S: target features [B1, C]
    f_T: source/mixed features [B2, C]
    k: top k samples to keep
    """
    f_S_mean = f_S.mean(0, keepdim=True)
    diff = f_T - f_S_mean
    mmd = diff.pow(2).sum(dim=1)
    csd = torch.nn.functional.cosine_similarity(f_T, f_S_mean, dim=1)
    osd = mmd * torch.exp(1 - csd)
    
    if osd.shape[0] > k:
        T_topk = osd.topk(k=k, largest=False)
    else: 
        return torch.arange(0, osd.shape[0])
    return T_topk[1]

def SFD_distance(f_S_1d, f_T_1d, f_S_2d, f_T_2d, k, lambda_sf=1.0):
    """
    f_S_1d: [B1, C], f_T_1d: [B2, C]
    f_S_2d: [B1, C, H, W], f_T_2d: [B2, C, H, W]
    k: top k samples to keep
    """
    f_S_mean = f_S_1d.mean(0, keepdim=True)
    diff = f_T_1d - f_S_mean
    mmd = diff.pow(2).sum(dim=1)
    csd = torch.nn.functional.cosine_similarity(f_T_1d, f_S_mean, dim=1)
    osd_spatial = mmd * torch.exp(1 - csd)
    

    fft_T = torch.fft.fft2(f_T_2d, dim=(-2, -1))
    fft_S = torch.fft.fft2(f_S_2d, dim=(-2, -1))
    
    amp_T = torch.fft.fftshift(torch.abs(fft_T), dim=(-2, -1))
    amp_S = torch.fft.fftshift(torch.abs(fft_S), dim=(-2, -1))
    
    H, W = amp_T.shape[-2:]
    h_start, h_end = H // 2 - H // 2 // 4, H // 2 + H // 2 // 4
    w_start, w_end = W // 2 - W // 2 // 4, W // 2 + W // 2 // 4
    
    low_amp_T = amp_T[..., h_start:h_end, w_start:w_end]
    low_amp_S = amp_S[..., h_start:h_end, w_start:w_end]
    
    low_amp_S_mean = low_amp_S.mean(0, keepdim=True)
    fdd = (low_amp_T - low_amp_S_mean).pow(2).mean(dim=(1, 2, 3))

    if f_T_1d.shape[0] > 1:
        osd_spatial_norm = (osd_spatial - osd_spatial.mean()) / (osd_spatial.std() + 1e-6)
        fdd_norm = (fdd - fdd.mean()) / (fdd.std() + 1e-6)
    else:
        osd_spatial_norm = osd_spatial
        fdd_norm = fdd
        
    sf_osd = osd_spatial_norm + lambda_sf * fdd_norm
    
    if sf_osd.shape[0] > k:
        T_topk = sf_osd.topk(k=k, largest=False)
    else: 
        return torch.arange(0, sf_osd.shape[0])
    return T_topk[1]


def train_one_epoch(self_lr_scheduler, lr_scheduler, model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    print_freq = kwargs.get('print_freq', 10)
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler = kwargs.get('lr_warmup_scheduler', None)

    cur_iters = epoch * len(data_loader)

    use_acrofod_mmd = hasattr(data_loader, '_target_loader') and hasattr(data_loader, '_mixed_loader')
    k_por = float(getattr(data_loader, 'k_por', kwargs.get('k_por', 0.8)))
    metric_type = getattr(data_loader, 'metric_type', kwargs.get('metric_type', 'mmd'))
    
    target_batches = None
    target_feature_mean = None
    target_feature_mean_1d = None
    target_feature_mean_2d = None
    
    if use_acrofod_mmd:
        target_batches = []
        sum_feat_1d = None
        sum_feat_2d = None
        count_feat = 0
        for batch in data_loader._target_loader:
            target_batches.append(batch)
            imgs, _tgts = batch
            imgs = imgs.to(device)
            if metric_type == 'sfd':
                feats_1d, feats_2d = get_feature(imgs, model, restore_train=False, return_map=True)
                s_1d = feats_1d.sum(0)
                s_2d = feats_2d.sum(0)
                sum_feat_1d = s_1d if sum_feat_1d is None else (sum_feat_1d + s_1d)
                sum_feat_2d = s_2d if sum_feat_2d is None else (sum_feat_2d + s_2d)
            else:
                feats = get_feature(imgs, model, restore_train=False)
                s = feats.sum(0)
                sum_feat_1d = s if sum_feat_1d is None else (sum_feat_1d + s)
            count_feat += int(imgs.shape[0])
            
        if count_feat > 0:
            if metric_type == 'sfd':
                target_feature_mean_1d = (sum_feat_1d / float(count_feat)).detach()
                target_feature_mean_2d = (sum_feat_2d / float(count_feat)).detach()
            else:
                target_feature_mean = (sum_feat_1d / float(count_feat)).detach()
        model.train()

    for i, batch_data in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # Handle dual-batch from OSDAFSDBatchCollateFunction
        if isinstance(batch_data, tuple) and len(batch_data) == 2 and isinstance(batch_data[0], tuple):
            (opt_samples, opt_targets), (sar_samples, sar_targets) = batch_data
            if use_acrofod_mmd and target_batches:
                sar_samples, sar_targets = random.choice(target_batches)
            opt_samples = opt_samples.to(device)
            sar_samples = sar_samples.to(device)
            opt_targets = [{k: v.to(device) for k, v in t.items()} for t in opt_targets]
            sar_targets = [{k: v.to(device) for k, v in t.items()} for t in sar_targets]

            # Inject domain labels for alignment loss
            for t in opt_targets:
                t['domain'] = torch.tensor([0], dtype=torch.int64, device=device)
            for t in sar_targets:
                t['domain'] = torch.tensor([1], dtype=torch.int64, device=device)

            # Extract features for filtering
            metric_type = getattr(data_loader, 'metric_type', kwargs.get('metric_type', 'mmd'))
            
            if metric_type == 'sfd':
                opt_features_1d, opt_features_2d = get_feature(opt_samples, model, restore_train=False, return_map=True)
                if target_feature_mean_1d is None or target_feature_mean_2d is None:
                    sar_features_1d, sar_features_2d = get_feature(sar_samples, model, restore_train=False, return_map=True)
                    ref_feat_1d = sar_features_1d.mean(0).detach()
                    ref_feat_2d = sar_features_2d.mean(0, keepdim=True).detach()
                else:
                    ref_feat_1d = target_feature_mean_1d
                    ref_feat_2d = target_feature_mean_2d.unsqueeze(0)
            elif metric_type != 'none':
                opt_features = get_feature(opt_samples, model, restore_train=False)
                if target_feature_mean is None:
                    sar_features = get_feature(sar_samples, model, restore_train=False)
                    ref_feat = sar_features.mean(0).detach()
                else:
                    ref_feat = target_feature_mean

            total_opt = int(opt_samples.shape[0])
            k_keep = int(total_opt * k_por)
            k_keep = max(1, min(total_opt, k_keep))

            if metric_type == 'mmd':
                topk_idx = MMD_distance(ref_feat.unsqueeze(0), opt_features, k_keep).cpu()
            elif metric_type == 'osd':
                topk_idx = OSD_distance(ref_feat.unsqueeze(0), opt_features, k_keep).cpu()
            elif metric_type == 'sfd':
                lambda_sf = float(getattr(data_loader, 'lambda_sf', kwargs.get('lambda_sf', 1.0)))
                topk_idx = SFD_distance(ref_feat_1d.unsqueeze(0), opt_features_1d, ref_feat_2d, opt_features_2d, k_keep, lambda_sf=lambda_sf).cpu()
            elif metric_type == 'none':
                topk_idx = torch.randperm(total_opt)[:k_keep].cpu()
            else:
                raise ValueError(f"Unknown metric_type: {metric_type}")

            selected_opt_samples = opt_samples[topk_idx]
            selected_opt_targets = [opt_targets[idx] for idx in topk_idx.tolist()]

            num_add = total_opt - k_keep
            if num_add > 0:
                rep = (torch.arange(num_add) % k_keep).tolist()
                added_opt_samples = selected_opt_samples[rep]
                added_opt_targets = [deepcopy(selected_opt_targets[j]) for j in rep]
                samples = torch.cat([selected_opt_samples, sar_samples, added_opt_samples], dim=0)
                targets = selected_opt_targets + sar_targets + added_opt_targets
            else:
                samples = torch.cat([selected_opt_samples, sar_samples], dim=0)
                targets = selected_opt_targets + sar_targets

            model.train()
        else:
            # Fallback for standard dataloader
            samples, targets = batch_data
            samples = samples.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step, epoch_step=len(data_loader))

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)

            if torch.isnan(outputs['pred_boxes']).any() or torch.isinf(outputs['pred_boxes']).any():
                print(outputs['pred_boxes'])
                state = model.state_dict()
                new_state = {}
                for key, value in model.state_dict().items():
                    # Replace 'module' with 'model' in each key
                    new_key = key.replace('module.', '')
                    # Add the updated key-value pair to the state dictionary
                    state[new_key] = value
                new_state['model'] = state
                dist_utils.save_on_master(new_state, "./NaN.pth")

            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            scaler.scale(loss).backward()

            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)

            loss : torch.Tensor = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()

            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

            optimizer.step()

        # ema
        if ema is not None:
            ema.update(model)

        if self_lr_scheduler:
            optimizer = lr_scheduler.step(cur_iters + i, optimizer)
        else:
            if lr_warmup_scheduler is not None:
                lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if writer and dist_utils.is_main_process() and global_step % 10 == 0:
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessor, data_loader, coco_evaluator: CocoEvaluator, device, output_dir=None):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessor.keys())
    iou_types = coco_evaluator.iou_types
    # coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        results = postprocessor(outputs, orig_target_sizes)

        # if 'segm' in postprocessor.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if output_dir is not None:
            import os
            import cv2
            import numpy as np
            
            vis_dir = os.path.join(output_dir, 'vis')
            os.makedirs(vis_dir, exist_ok=True)
            
            # get class names if possible
            cat_names = {}
            if hasattr(data_loader.dataset, 'coco'):
                cats = data_loader.dataset.coco.loadCats(data_loader.dataset.coco.getCatIds())
                cat_names = {cat['id']: cat['name'] for cat in cats}

            for target, output in zip(targets, results):
                image_id = target['image_id'].item()
                if hasattr(data_loader.dataset, 'coco') and hasattr(data_loader.dataset, 'img_folder'):
                    img_info = data_loader.dataset.coco.loadImgs([image_id])[0]
                    img_path = os.path.join(data_loader.dataset.img_folder, img_info['file_name'])
                    
                    if os.path.exists(img_path):
                        img = cv2.imread(img_path)
                        if img is not None:
                            scores = output['scores'].cpu().numpy()
                            labels = output['labels'].cpu().numpy()
                            boxes = output['boxes'].cpu().numpy()
                            
                            keep = scores > 0.3
                            scores = scores[keep]
                            labels = labels[keep]
                            boxes = boxes[keep]
                            
                            for score, label, box in zip(scores, labels, boxes):
                                x1, y1, x2, y2 = map(int, box)
                                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                class_name = cat_names.get(label, str(label))
                                text = f"{class_name}:{score:.2f}"
                                cv2.putText(img, text, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                            
                            save_path = os.path.join(vis_dir, f"{img_info['file_name']}")
                            # handle subdirectories in file_name if any
                            os.makedirs(os.path.dirname(save_path), exist_ok=True)
                            cv2.imwrite(save_path, img)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator.labels is not None:
        
        import numpy as np
        from tabulate import tabulate
        
        res_per_type = {}
        headers = ['class']

        for iou_type in coco_evaluator.iou_types:
            if iou_type not in coco_evaluator.coco_eval:
                continue
            
            precisions = coco_evaluator.coco_eval[iou_type].eval['precision']
            ap = np.mean(precisions[..., 0, -1], axis=(0, 1)) * 100
            ap_50 = np.mean(precisions[0, :, :, 0, -1], axis=0) * 100
            
            prefix = 'bbox' if iou_type == 'bbox' else 'segm'
            headers.extend([f'{prefix}-AP', f'{prefix}-AP50'])
            res_per_type[iou_type] = (ap, ap_50)

        # Construct rows by merging metrics for each class
        table_data = []
        for k, name in enumerate(coco_evaluator.labels):
            row = [name]
            for iou_type in coco_evaluator.iou_types:
                if iou_type in res_per_type:
                    ap, ap_50 = res_per_type[iou_type]
                    row.extend([f'{ap[k]:.2f}', f'{ap_50[k]:.2f}'])
            table_data.append(row)

        print(f"\n### Class-wise Evaluation Metrics ###")
        print(tabulate(table_data, headers=headers, tablefmt='pretty'))
        
    
    if coco_evaluator is not None:
        if 'segm' in iou_types:
            stats['coco_eval_mask'] = coco_evaluator.coco_eval['segm'].stats.tolist()
        elif 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()

    return stats, coco_evaluator
