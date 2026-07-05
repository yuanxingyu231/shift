#!/usr/bin/env python
import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from feeders.custom_feeder import CustomFeeder
from model.shift_gcn import Model


METRIC_NAMES = [
    'accuracy',
    'balanced_accuracy',
    'precision_macro',
    'precision_weighted',
    'recall_macro',
    'recall_weighted',
    'f1_macro',
    'f1_weighted',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Shift-GCN left/right five-fold comparison')
    parser.add_argument('--config', default='config/custom/shift_gcn_cv.yaml')
    parser.add_argument('--side', choices=['left', 'right', 'both'])
    parser.add_argument('--folds', type=int, nargs='+')
    parser.add_argument('--device', help='auto, cpu, mps, cuda, or cuda:0')
    return parser.parse_args()


def validate_config(config):
    required = {
        'data_roots', 'side', 'folds', 'output_dir', 'sample_step',
        'target_frame', 'exclude_joints', 'num_class', 'initialization',
        'batch_size', 'num_workers', 'max_epoch', 'base_lr', 'momentum',
        'weight_decay', 'eta_min', 'label_smoothing', 'weighted_sampler',
        'class_weight', 'seed', 'device',
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f'missing config keys: {missing}')
    if config['initialization'] != 'random':
        raise ValueError('pretrained initialization is disabled; use initialization: random')
    if config['side'] not in ('left', 'right', 'both'):
        raise ValueError('side must be left, right, or both')
    if not config['folds'] or any(int(fold) <= 0 for fold in config['folds']):
        raise ValueError('folds must contain positive integers')
    if int(config['num_class']) <= 1:
        raise ValueError('num_class must be greater than one')
    if int(config['batch_size']) <= 0 or int(config['max_epoch']) <= 0:
        raise ValueError('batch_size and max_epoch must be positive')
    if not 0 <= float(config['label_smoothing']) < 1:
        raise ValueError('label_smoothing must be in [0, 1)')
    for side in ('left', 'right'):
        if side not in config['data_roots'] or side not in config['exclude_joints']:
            raise ValueError(f'missing {side} data root or exclude_joints setting')
        root = Path(config['data_roots'][side])
        if not root.is_dir():
            raise FileNotFoundError(f'{side} data root does not exist: {root}')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name):
    if name == 'mps':
        if not hasattr(torch.backends, 'mps') or not torch.backends.mps.is_built():
            raise RuntimeError('this PyTorch build does not include MPS support')
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                'MPS was requested but is unavailable. Run with a native Apple-Silicon '
                'Python/PyTorch environment and verify torch.backends.mps.is_available().'
            )
        return torch.device('mps')
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def print_metrics(side, fold, metrics):
    epoch = metrics['epoch']
    print(f'\n===== {side} fold {fold} Epoch {epoch} 验证集指标 =====')
    print(f'准确率 (Accuracy): {metrics["accuracy"]:.4f}')
    print(f'平衡准确率 (Balanced Accuracy): {metrics["balanced_accuracy"]:.4f}')
    print(f'精确率 (macro): {metrics["precision_macro"]:.4f}')
    print(f'召回率 (macro): {metrics["recall_macro"]:.4f}')
    print(f'F1-score (macro): {metrics["f1_macro"]:.4f}')
    print(f'精确率 (weighted): {metrics["precision_weighted"]:.4f}')
    print(f'召回率 (weighted): {metrics["recall_weighted"]:.4f}')
    print(f'F1-score (weighted): {metrics["f1_weighted"]:.4f}')
    print('===== 每个类别的详细指标 =====')
    print('类别\tPrecision\tRecall\tF1-score\tSupport')
    for class_id, row in metrics['per_class'].items():
        print(
            f'{row["name"]}\t{row["precision"]:.4f}\t\t{row["recall"]:.4f}\t'
            f'{row["f1_score"]:.4f}\t\t{int(row["support"])}'
        )


def confusion_metrics(labels, predictions, num_class):
    confusion = np.zeros((num_class, num_class), dtype=np.int64)
    for target, prediction in zip(labels, predictions):
        confusion[int(target), int(prediction)] += 1

    per_class = {}
    for cls in range(num_class):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        support = confusion[cls, :].sum()
        precision = float(tp / (tp + fp)) if tp + fp else 0.0
        recall = float(tp / (tp + fn)) if tp + fn else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        per_class[cls] = {
            'name': f'类别 {cls}',
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'support': int(support),
        }

    total = confusion.sum()
    weighted = lambda key: float(
        sum(row[key] * row['support'] for row in per_class.values()) / total
    )

    observed_classes = np.unique(np.asarray(labels, dtype=np.int64))
    return {
        'accuracy': float(np.trace(confusion) / total),
        'balanced_accuracy': float(
            np.mean([per_class[int(cls)]['recall'] for cls in observed_classes])
        ),
        'precision_macro': float(np.mean([row['precision'] for row in per_class.values()])),
        'precision_weighted': weighted('precision'),
        'recall_macro': float(np.mean([row['recall'] for row in per_class.values()])),
        'recall_weighted': weighted('recall'),
        'f1_macro': float(np.mean([row['f1_score'] for row in per_class.values()])),
        'f1_weighted': weighted('f1_score'),
        'per_class': per_class,
        'y_true': [int(value) for value in labels],
        'y_pred': [int(value) for value in predictions],
    }


def build_loaders(config, side, fold, device):
    fold_dir = Path(config['data_roots'][side]) / f'fold_{fold}'
    train_set = CustomFeeder(
        fold_dir / 'train_data.npy',
        fold_dir / 'train_label.pkl',
        sample_step=config['sample_step'],
        target_frame=config['target_frame'],
        exclude_joints=config['exclude_joints'][side],
    )
    eval_set = CustomFeeder(
        fold_dir / 'eval_data.npy',
        fold_dir / 'eval_label.pkl',
        sample_step=config['sample_step'],
        target_frame=config['target_frame'],
        exclude_joints=config['exclude_joints'][side],
    )
    for split, dataset in (('train', train_set), ('eval', eval_set)):
        unique_labels = np.unique(dataset.label)
        if unique_labels[-1] >= config['num_class']:
            raise ValueError(
                f'{side} fold {fold} {split} labels {unique_labels.tolist()} '
                f'do not fit num_class={config["num_class"]}'
            )
    if (
        train_set.in_channels != eval_set.in_channels
        or train_set.num_point != eval_set.num_point
        or train_set.num_person != eval_set.num_person
    ):
        raise ValueError(f'inconsistent train/eval shapes in {fold_dir}')

    sampler = None
    shuffle = True
    if config['weighted_sampler']:
        counts = np.bincount(train_set.label, minlength=config['num_class']).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError(f'fold {fold} has an empty training class: {counts.tolist()}')
        sample_weights = (1.0 / counts)[train_set.label]
        generator = torch.Generator().manual_seed(config['seed'])
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        shuffle = False

    loader_args = {
        'batch_size': config['batch_size'],
        'num_workers': config['num_workers'],
        'pin_memory': device.type == 'cuda',
    }
    train_loader = DataLoader(train_set, shuffle=shuffle, sampler=sampler, **loader_args)
    eval_loader = DataLoader(eval_set, shuffle=False, **loader_args)
    return train_loader, eval_loader


def evaluate(model, loader, criterion, device, num_class):
    model.eval()
    total_loss = 0.0
    labels = []
    predictions = []
    with torch.no_grad():
        for data, target, _ in loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            logits = model(data)
            total_loss += criterion(logits, target).item()
            labels.extend(target.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    metrics = confusion_metrics(labels, predictions, num_class)
    metrics['loss'] = total_loss / len(loader)
    return metrics


def train_fold(config, side, fold, device):
    set_seed(config['seed'])
    train_loader, eval_loader = build_loaders(config, side, fold, device)
    dataset = train_loader.dataset
    model = Model(
        num_class=config['num_class'],
        num_point=dataset.num_point,
        num_person=dataset.num_person,
        in_channels=dataset.in_channels,
        graph='graph.ntu_rgb_d.Graph',
        graph_args={'labeling_mode': 'spatial'},
    ).to(device)
    counts = np.bincount(dataset.label, minlength=config['num_class']).astype(np.float32)
    loss_weight = None
    if config['class_weight']:
        loss_weight = torch.as_tensor(
            counts.sum() / (config['num_class'] * counts),
            dtype=torch.float32,
            device=device,
        )
    criterion = torch.nn.CrossEntropyLoss(
        weight=loss_weight,
        label_smoothing=config['label_smoothing'],
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config['base_lr'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay'],
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['max_epoch'],
        eta_min=config['eta_min'],
    )

    fold_dir = Path(config['output_dir']) / side / f'fold_{fold}'
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_metrics = None
    history = []
    for epoch in range(config['max_epoch']):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_samples = 0
        for data, target, _ in train_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(data)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            train_loss += loss.item()
            train_correct += logits.argmax(dim=1).eq(target).sum().item()
            train_samples += len(target)

        metrics = evaluate(model, eval_loader, criterion, device, config['num_class'])
        metrics['epoch'] = epoch
        metrics['train_loss'] = train_loss / len(train_loader)
        metrics['train_accuracy'] = train_correct / train_samples
        metrics['lr'] = optimizer.param_groups[0]['lr']
        history.append(metrics)
        print_metrics(side, fold, metrics)
        improved = best_metrics is None or metrics['f1_macro'] > best_metrics['f1_macro']
        if improved:
            best_metrics = metrics
            torch.save(
                {
                    'model': model.state_dict(),
                    'side': side,
                    'fold': fold,
                    'epoch': epoch,
                    'metrics': best_metrics,
                    'config': config,
                },
                fold_dir / 'best_model.pt',
            )
        print(
            f'{side} fold={fold} epoch={epoch:03d} '
            f'train_loss={metrics["train_loss"]:.4f} eval_loss={metrics["loss"]:.4f} '
            f'train_acc={metrics["train_accuracy"]:.4f} '
            f'acc={metrics["accuracy"]:.4f} macro_f1={metrics["f1_macro"]:.4f}'
        )
        scheduler.step()

    with open(fold_dir / 'history.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(fold_dir / 'best_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(best_metrics, f, ensure_ascii=False, indent=2)
    return best_metrics


def write_summary(config, side, fold_results):
    metrics_summary = {
        name: {
            'mean': float(np.mean([row[name] for row in fold_results])),
            'std': (
                float(np.std([row[name] for row in fold_results], ddof=1))
                if len(fold_results) > 1 else 0.0
            ),
        }
        for name in METRIC_NAMES
    }
    class_ids = range(config['num_class'])
    per_class_summary = {}
    for cls in class_ids:
        per_class_summary[cls] = {}
        for name in ['precision', 'recall', 'f1_score', 'support']:
            values = [row['per_class'][cls][name] for row in fold_results]
            per_class_summary[cls][name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
    metrics_summary['per_class'] = per_class_summary
    summary = {
        'side': side,
        'metrics_summary': metrics_summary,
        'fold_results': fold_results,
    }
    side_dir = Path(config['output_dir']) / side
    with open(side_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(side_dir / 'fold_metrics.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['fold', 'best_epoch'] + METRIC_NAMES)
        writer.writeheader()
        for fold, metrics in zip(config['folds'], fold_results):
            writer.writerow({
                'fold': fold,
                'best_epoch': metrics['epoch'],
                **{name: metrics[name] for name in METRIC_NAMES},
            })
    printable = {
        name: f'{metrics_summary[name]["mean"]:.4f} ± {metrics_summary[name]["std"]:.4f}'
        for name in METRIC_NAMES
    }
    print(f'\n{"=" * 100}')
    print(f'{side} 五折总体指标（mean ± sample std）')
    for name in METRIC_NAMES:
        print(f'{name}: {printable[name]}')
    print('\n各折详细指标：')
    print('fold\t' + '\t'.join(METRIC_NAMES))
    for fold, metrics in zip(config['folds'], fold_results):
        values = '\t'.join(f'{metrics[name]:.4f}' for name in METRIC_NAMES)
        print(f'{fold}\t{values}')
    print('\n每个类别五折平均指标：')
    for class_id, values in per_class_summary.items():
        print(f'类别 {class_id}:')
        for name in ['precision', 'recall', 'f1_score', 'support']:
            summary = values[name]
            print(f'  {name}: {summary["mean"]:.4f} ± {summary["std"]:.4f}')
    print(f'{"=" * 100}')


def main():
    args = parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if args.side:
        config['side'] = args.side
    if args.folds:
        config['folds'] = args.folds
    if args.device:
        config['device'] = args.device

    validate_config(config)
    device = resolve_device(config['device'])
    sides = ['left', 'right'] if config['side'] == 'both' else [config['side']]
    Path(config['output_dir']).mkdir(parents=True, exist_ok=True)
    with open(Path(config['output_dir']) / 'resolved_config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    print(
        f'device={device}; sides={sides}; folds={config["folds"]}; '
        'initialization=random (no pretrained weights)'
    )

    for side in sides:
        results = [train_fold(config, side, fold, device) for fold in config['folds']]
        write_summary(config, side, results)


if __name__ == '__main__':
    main()
