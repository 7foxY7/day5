"""Общий цикл: CPU, clipping, early stopping и независимые checkpoints."""
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def make_loader(x, y, batch_size=64):
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                      batch_size=batch_size, shuffle=False)


def run_epoch(model, loader, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, seen = 0.0, 0
    for x, y in loader:
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total += float(loss.detach()) * len(x)
        seen += len(x)
    if not seen:
        raise ValueError('Empty loader')
    return total / seen


def fit(model, train, val, name, lr=1e-3, max_epochs=40, patience=8, loss_fn=None):
    loss_fn = loss_fn if loss_fn is not None else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, anchor, stale = float('inf'), float('inf'), 0
    best_state, best_epoch, history = None, 0, []
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        tr = run_epoch(model, train, loss_fn, optimizer)
        va = run_epoch(model, val, loss_fn)
        history.append({'epoch': epoch, 'train_loss': tr, 'val_loss': va})
        # Всегда сохраняем настоящий минимум; min_delta относится только к терпению.
        if va < best_loss:
            best_loss, best_epoch = va, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if va < anchor - 1e-4:
            anchor, stale = va, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f'{name}: epoch {epoch}, train={tr:.5f}, val={va:.5f}', flush=True)
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError('No checkpoint')
    model.load_state_dict(best_state)
    elapsed = time.perf_counter() - start
    torch.save(best_state, f'weights/{name}.pt')
    pd.DataFrame(history).to_csv(f'results/{name}_history.csv', index=False)
    return {'best_epoch': best_epoch, 'best_val_loss': best_loss,
            'epochs_run': len(history), 'seconds': elapsed,
            'parameters': sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def predict(model, loader, probability=False):
    model.eval()
    predictions, truth = [], []
    for x, y in loader:
        out = model(x)
        predictions.append((out.sigmoid() if probability else out).numpy())
        truth.append(y.numpy())
    return np.concatenate(predictions).ravel(), np.concatenate(truth).ravel()


def regression_metrics(truth, pred):
    return {'MAE': float(np.mean(np.abs(truth - pred))),
            'RMSE': float(np.sqrt(np.mean((truth - pred) ** 2)))}


def binary_metrics(truth, pred):
    truth, pred = np.asarray(truth, dtype=bool), np.asarray(pred, dtype=bool)
    tp, fp = int((truth & pred).sum()), int((~truth & pred).sum())
    tn, fn = int((~truth & ~pred).sum()), int((truth & ~pred).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn, 'precision': precision,
            'recall': recall, 'F1': 2 * precision * recall / max(precision + recall, 1e-12),
            'accuracy': (tp + tn) / len(truth), 'positive_rate': float(truth.mean())}


def choose_threshold(prob, truth):
    if np.unique(truth).size < 2:
        raise ValueError('Validation must contain both classes to tune F1')
    grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
    # При равном F1 предпочитаем порог ближе к исходному 0.5.
    return float(max(grid, key=lambda t: (binary_metrics(truth, prob >= t)['F1'], -abs(t-0.5))))
