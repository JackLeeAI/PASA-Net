"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import copy
import re

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from ._config import BaseConfig
from .workspace import create
from .yaml_utils import load_config, merge_config, merge_dict


class YAMLConfig(BaseConfig):
    def __init__(self, cfg_path: str, **kwargs) -> None:
        super().__init__()

        cfg = load_config(cfg_path)
        cfg = merge_dict(cfg, kwargs)

        self.yaml_cfg = copy.deepcopy(cfg)
        self.reset_cfg()

        for k in super().__dict__:
            if not k.startswith('_') and k in cfg:
                self.__dict__[k] = cfg[k]

    @property
    def global_cfg(self, ):
        return merge_config(self.yaml_cfg, inplace=False, overwrite=False)

    @property
    def model(self, ) -> torch.nn.Module:
        if self._model is None and 'model' in self.yaml_cfg:
            self._model = create(self.yaml_cfg['model'], self.global_cfg)
        return super().model

    @property
    def postprocessor(self, ) -> torch.nn.Module:
        if self._postprocessor is None and 'postprocessor' in self.yaml_cfg:
            self._postprocessor = create(self.yaml_cfg['postprocessor'], self.global_cfg)
        return super().postprocessor

    @property
    def criterion(self, ) -> torch.nn.Module:
        if self._criterion is None and 'criterion' in self.yaml_cfg:
            self._criterion = create(self.yaml_cfg['criterion'], self.global_cfg)
        return super().criterion

    @property
    def optimizer(self, ) -> optim.Optimizer:
        if self._optimizer is None and 'optimizer' in self.yaml_cfg:
            params = self.get_optim_params(self.yaml_cfg['optimizer'], self.model)
            self._optimizer = create('optimizer', self.global_cfg, params=params)
        return super().optimizer

    @property
    def lr_scheduler(self, ) -> optim.lr_scheduler.LRScheduler:
        if self._lr_scheduler is None and 'lr_scheduler' in self.yaml_cfg:
            self._lr_scheduler = create('lr_scheduler', self.global_cfg, optimizer=self.optimizer)
        return super().lr_scheduler

    @property
    def lr_warmup_scheduler(self, ) -> optim.lr_scheduler.LRScheduler:
        if self._lr_warmup_scheduler is None and 'lr_warmup_scheduler' in self.yaml_cfg :
            self._lr_warmup_scheduler = create('lr_warmup_scheduler', self.global_cfg, lr_scheduler=self.lr_scheduler)
        return super().lr_warmup_scheduler

    @property
    def train_dataloader(self, ) -> DataLoader:
        if self._train_dataloader is None and 'train_dataloader' in self.yaml_cfg:
            self._train_dataloader = self.build_dataloader('train_dataloader')
        return super().train_dataloader

    @property
    def val_dataloader(self, ) -> DataLoader:
        if self._val_dataloader is None and 'val_dataloader' in self.yaml_cfg:
            self._val_dataloader = self.build_dataloader('val_dataloader')
        return super().val_dataloader

    @property
    def ema(self, ) -> torch.nn.Module:
        if self._ema is None and self.yaml_cfg.get('use_ema', False):
            self._ema = create('ema', self.global_cfg, model=self.model)
        return super().ema

    @property
    def scaler(self, ):
        if self._scaler is None and self.yaml_cfg.get('use_amp', False):
            self._scaler = create('scaler', self.global_cfg)
        return super().scaler

    @property
    def evaluator(self, ):
        if self._evaluator is None and 'evaluator' in self.yaml_cfg:
            if self.yaml_cfg['evaluator']['type'] == 'CocoEvaluator':
                from ..data import get_coco_api_from_dataset
                ds = self.val_dataloader.dataset
                for _ in range(10):
                    if hasattr(ds, 'label2category'):
                        break
                    if hasattr(ds, 'dataset'):
                        ds = ds.dataset
                    else:
                        break
                label2category = getattr(ds, 'label2category', None)
                base_ds = get_coco_api_from_dataset(self.val_dataloader.dataset)
                self._evaluator = create('evaluator', self.global_cfg, coco_gt=base_ds, label2category=label2category)
            else:
                raise NotImplementedError(f"{self.yaml_cfg['evaluator']['type']}")
        return super().evaluator

    @staticmethod
    def get_optim_params(cfg: dict, model: nn.Module):
        """
        E.g.:
            ^(?=.*a)(?=.*b).*$  means including a and b
            ^(?=.*(?:a|b)).*$   means including a or b
            ^(?=.*a)(?!.*b).*$  means including a, but not b
        """
        assert 'type' in cfg, ''
        cfg = copy.deepcopy(cfg)

        if 'params' not in cfg:
            return model.parameters()

        assert isinstance(cfg['params'], list), ''

        param_groups = []
        visited = []
        for pg in cfg['params']:
            pattern = pg['params']
            params = {k: v for k, v in model.named_parameters() if v.requires_grad and len(re.findall(pattern, k)) > 0}
            pg['params'] = params.values()
            param_groups.append(pg)
            visited.extend(list(params.keys()))
            # print(params.keys())

        names = [k for k, v in model.named_parameters() if v.requires_grad]

        if len(visited) < len(names):
            unseen = set(names) - set(visited)
            params = {k: v for k, v in model.named_parameters() if v.requires_grad and k in unseen}
            param_groups.append({'params': params.values()})
            visited.extend(list(params.keys()))
            # print(params.keys())

        assert len(visited) == len(names), ''

        return param_groups

    @staticmethod
    def get_rank_batch_size(cfg):
        """compute batch size for per rank if total_batch_size is provided.
        """
        total_batch_size = cfg.get('total_batch_size', None)
        batch_size = cfg.get('batch_size', None)
        assert (total_batch_size is None) != (batch_size is None), '`batch_size` or `total_batch_size` should be choosed one'

        if total_batch_size is None:
            bs = batch_size
        else:
            from ..misc import dist_utils
            assert total_batch_size % dist_utils.get_world_size() == 0, \
                'total_batch_size should be divisible by world size'
            bs = total_batch_size // dist_utils.get_world_size()
        return bs

    def build_dataloader(self, name: str):
        bs = self.get_rank_batch_size(self.yaml_cfg[name])
        global_cfg = self.global_cfg
        if 'total_batch_size' in global_cfg[name]:
            # pop unexpected key for dataloader init
            _ = global_cfg[name].pop('total_batch_size')
        loader = create(name, global_cfg, batch_size=bs)
        loader.shuffle = self.yaml_cfg[name].get('shuffle', False)
        return loader

    @staticmethod
    def _splice_inject_ops_after_convert_pil(transforms: dict) -> None:
        """
        Merge helper: dataset YAML can set `inject_ops_after_convert_pil` (list of op dicts)
        without replacing the full `ops` list from base configs. Ops are inserted right after
        the first `ConvertPILImage` (before `Normalize`), then the inject key is removed so
        Compose does not see it.
        """
        inject_key = 'inject_ops_after_convert_pil'
        if inject_key not in transforms:
            return
        to_insert = transforms.pop(inject_key, None)
        if not to_insert:
            return
        ops = transforms.get('ops')
        if not isinstance(ops, list):
            return
        insert_at = -1
        for i, op in enumerate(ops):
            if isinstance(op, dict) and op.get('type') == 'ConvertPILImage':
                insert_at = i
                break
        if insert_at < 0:
            for i, op in enumerate(ops):
                if isinstance(op, dict) and op.get('type') == 'Normalize':
                    insert_at = i - 1
                    break
        if insert_at < 0:
            import warnings
            warnings.warn(
                'inject_ops_after_convert_pil set but no ConvertPILImage/Normalize in ops; '
                'appending inject ops at end of ops list.',
                UserWarning,
            )
            insert_at = len(ops) - 1
        for j, extra in enumerate(copy.deepcopy(to_insert)):
            ops.insert(insert_at + 1 + j, extra)

    def reset_cfg(self):
        """reset tranforms size according to input size, and check stop_epoch for training transforms.
        """
        input_size = self.yaml_cfg['eval_spatial_size'][0]
        
        def simple_glom(data, path, default=None):
            for key in path.split("."):
                if isinstance(data, dict) and key in data:
                    data = data[key]
                else:
                    return default
            return data

        train_tfs = []
        val_tfs = []

        # Copy transforms from dataset to opt/sar datasets if they exist
        dataset_transforms = simple_glom(self.yaml_cfg, 'train_dataloader.dataset.transforms')
        if dataset_transforms:
            if 'type' not in self.yaml_cfg['train_dataloader']['dataset']['transforms']:
                self.yaml_cfg['train_dataloader']['dataset']['transforms']['type'] = 'Compose'
            if 'opt_dataset' in self.yaml_cfg['train_dataloader']['dataset']:
                if 'transforms' not in self.yaml_cfg['train_dataloader']['dataset']['opt_dataset'] or not self.yaml_cfg['train_dataloader']['dataset']['opt_dataset'].get('transforms', {}).get('ops'):
                    opt_tfs = self.yaml_cfg['train_dataloader']['dataset']['opt_dataset'].get('transforms', {})
                    opt_tfs.update(copy.deepcopy(dataset_transforms))
                    if 'type' not in opt_tfs:
                        opt_tfs['type'] = 'Compose'
                    self.yaml_cfg['train_dataloader']['dataset']['opt_dataset']['transforms'] = opt_tfs
            if 'sar_dataset' in self.yaml_cfg['train_dataloader']['dataset']:
                if 'transforms' not in self.yaml_cfg['train_dataloader']['dataset']['sar_dataset'] or not self.yaml_cfg['train_dataloader']['dataset']['sar_dataset'].get('transforms', {}).get('ops'):
                    sar_tfs = self.yaml_cfg['train_dataloader']['dataset']['sar_dataset'].get('transforms', {})
                    sar_tfs.update(copy.deepcopy(dataset_transforms))
                    if 'type' not in sar_tfs:
                        sar_tfs['type'] = 'Compose'
                    self.yaml_cfg['train_dataloader']['dataset']['sar_dataset']['transforms'] = sar_tfs

        if simple_glom(self.yaml_cfg, 'train_dataloader.dataset.opt_dataset.transforms'):
            train_tfs.append(simple_glom(self.yaml_cfg, 'train_dataloader.dataset.opt_dataset.transforms'))
        if simple_glom(self.yaml_cfg, 'train_dataloader.dataset.sar_dataset.transforms'):
            train_tfs.append(simple_glom(self.yaml_cfg, 'train_dataloader.dataset.sar_dataset.transforms'))
        if simple_glom(self.yaml_cfg, 'train_dataloader.dataset.transforms'):
            train_tfs.append(simple_glom(self.yaml_cfg, 'train_dataloader.dataset.transforms'))

        if simple_glom(self.yaml_cfg, 'train_dataloader.mixed_dataset.transforms'):
            train_tfs.append(simple_glom(self.yaml_cfg, 'train_dataloader.mixed_dataset.transforms'))
        if simple_glom(self.yaml_cfg, 'train_dataloader.target_dataset.transforms'):
            train_tfs.append(simple_glom(self.yaml_cfg, 'train_dataloader.target_dataset.transforms'))

        # Same for validation
        val_dataset_transforms = simple_glom(self.yaml_cfg, 'val_dataloader.dataset.transforms')
        if val_dataset_transforms:
            if 'type' not in self.yaml_cfg['val_dataloader']['dataset']['transforms']:
                self.yaml_cfg['val_dataloader']['dataset']['transforms']['type'] = 'Compose'
            if 'opt_dataset' in self.yaml_cfg.get('val_dataloader', {}).get('dataset', {}):
                if 'transforms' not in self.yaml_cfg['val_dataloader']['dataset']['opt_dataset'] or not self.yaml_cfg['val_dataloader']['dataset']['opt_dataset'].get('transforms', {}).get('ops'):
                    opt_tfs = self.yaml_cfg['val_dataloader']['dataset']['opt_dataset'].get('transforms', {})
                    opt_tfs.update(copy.deepcopy(val_dataset_transforms))
                    if 'type' not in opt_tfs:
                        opt_tfs['type'] = 'Compose'
                    self.yaml_cfg['val_dataloader']['dataset']['opt_dataset']['transforms'] = opt_tfs
            if 'sar_dataset' in self.yaml_cfg.get('val_dataloader', {}).get('dataset', {}):
                if 'transforms' not in self.yaml_cfg['val_dataloader']['dataset']['sar_dataset'] or not self.yaml_cfg['val_dataloader']['dataset']['sar_dataset'].get('transforms', {}).get('ops'):
                    sar_tfs = self.yaml_cfg['val_dataloader']['dataset']['sar_dataset'].get('transforms', {})
                    sar_tfs.update(copy.deepcopy(val_dataset_transforms))
                    if 'type' not in sar_tfs:
                        sar_tfs['type'] = 'Compose'
                    self.yaml_cfg['val_dataloader']['dataset']['sar_dataset']['transforms'] = sar_tfs

        if simple_glom(self.yaml_cfg, 'val_dataloader.dataset.transforms'):
            val_tfs.append(simple_glom(self.yaml_cfg, 'val_dataloader.dataset.transforms'))

        for train_tf in train_tfs:
            self._splice_inject_ops_after_convert_pil(train_tf)
        
        train_ops_list = [tf.get('ops') for tf in train_tfs if isinstance(tf, dict)]
        val_ops_list = [tf.get('ops') for tf in val_tfs if isinstance(tf, dict)]
        
        for ops in train_ops_list + val_ops_list:
            if not ops:
                continue
            for op in ops:
                t = op.get("type")
                if t == "Mosaic":
                    op["output_size"] = input_size
                elif t == "Resize":
                    op["size"] = (input_size, input_size)
        
        for train_tf in train_tfs:
            stop_aug_epoch = train_tf.get('stop_epoch')
            if stop_aug_epoch is not None:
                epochs = self.yaml_cfg['epochs']
                no_aug_epoch = epochs - stop_aug_epoch
                if not 0 <= no_aug_epoch <= 5:
                    train_tf['stop_epoch'] = epochs - 2
                    import warnings
                    warnings.warn(
                        "'stop_epoch' was not correctly set for training transforms. "
                        "Automatically adjusted to: epochs - 2.",
                        UserWarning)
        
