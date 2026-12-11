"""Полный протокол; выбор моделей завершается до открытия test."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_setup import load_series, make_windows, robust_bounds, save_json, target_ids, train_scaler
from models import SequenceModel
from training import binary_metrics, choose_threshold, fit, make_loader, predict, regression_metrics, seed_everything


BASE = dict(cell='lstm', window=48, hidden=32, layers=1, dropout=0.0, lr=1e-3)
RUNS = [
    ('RNN-0', {**BASE, 'cell': 'rnn'}),
    ('LSTM-0', BASE),
    ('LSTM-window24', {**BASE, 'window': 24}),
    ('LSTM-window168', {**BASE, 'window': 168}),
    ('LSTM-hidden16', {**BASE, 'hidden': 16}),
    ('LSTM-layers2', {**BASE, 'layers': 2}),
    ('LSTM-dropout01', {**BASE, 'layers': 2, 'dropout': 0.1}),
    ('LSTM-lr0003', {**BASE, 'lr': 3e-4}),
]


def make_model(cfg):
    return SequenceModel(**{k: cfg[k] for k in ['cell', 'hidden', 'layers', 'dropout']})


def main():
    Path('results').mkdir(exist_ok=True)
    Path('weights').mkdir(exist_ok=True)
    frame, values, observed = load_series()
    n = len(values)
    train_end, val_end = int(0.7 * n), int(0.85 * n)
    mean, std = train_scaler(values, observed, train_end)
    scaled = (values - mean) / std
    ids = {key: target_ids(values, observed, start, end)
           for key, start, end in [('train', 0, train_end), ('validation', train_end, val_end), ('test', val_end, n)]}
    protocol = {
        'seed': 42, 'horizon_hours': 1, 'batch_size': 64, 'shuffle': False,
        'max_epochs': 40, 'patience': 8, 'min_delta': 1e-4, 'clip_grad_norm': 1.0,
        'selection': 'lowest validation MSE; earliest run wins exact ties',
        'common_target_start': 168, 'train_end_exclusive': train_end,
        'validation_end_exclusive': val_end, 'scaler': {'mean': mean, 'std': std},
        'splits': {k: {'targets': len(v), 'first_target': str(frame.index[v[0]]),
                       'last_target': str(frame.index[v[-1]]), 'target_ids': v.tolist()}
                   for k, v in ids.items()},
        'runs': [{'name': name, **cfg} for name, cfg in RUNS],
        'test_policy': 'One final pass for selected regression model and classifier; no retuning.',
    }
    save_json('results/protocol.json', protocol)
    save_json('results/environment.json', {'python': platform.python_version(),
        'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
        'device': 'cpu', 'threads': 4, 'machine': platform.machine(),
        'deterministic_algorithms': True, 'mps_available': torch.backends.mps.is_available()})
    rows = []
    for name, cfg in RUNS:
        seed_everything()
        model = make_model(cfg)
        loaders = {k: make_loader(*make_windows(scaled, ids[k], cfg['window'])) for k in ['train', 'validation']}
        summary = fit(model, loaders['train'], loaders['validation'], name, lr=cfg['lr'])
        p, y = predict(model, loaders['validation'])
        rows.append({'name': name, **cfg, **summary,
                     **{f'val_{k}': v for k, v in regression_metrics(y*std+mean, p*std+mean).items()}})
        pd.DataFrame(rows).to_csv('results/experiments.csv', index=False)
    best = min(rows, key=lambda row: row['best_val_loss'])
    val_ids = ids['validation']
    val_baselines = {name: regression_metrics(values[val_ids], values[val_ids-lag])
                     for name, lag in [('last_value', 1), ('previous_day', 24)]}
    # Аномалия — отклонение следующего значения от robust-границ train.
    median, scale = robust_bounds(values[:train_end][observed[:train_end]])
    labels = (np.abs(values-median)/scale > 3.5).astype(np.float32)
    class_loaders = {k: make_loader(*make_windows(scaled, ids[k], 48, labels)) for k in ['train', 'validation']}
    train_labels = labels[ids['train']]
    positive = int(train_labels.sum())
    if positive == 0 or positive == len(train_labels):
        raise ValueError('Train must contain both classes')
    pos_weight = float((len(train_labels)-positive)/positive)
    seed_everything()
    classifier = SequenceModel()
    classifier_summary = fit(classifier, class_loaders['train'], class_loaders['validation'],
                             'classifier', max_epochs=50, patience=6,
                             loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight])))
    val_prob, val_truth = predict(classifier, class_loaders['validation'], probability=True)
    threshold = choose_threshold(val_prob, val_truth)
    pd.DataFrame({'timestamp': frame.index[val_ids], 'truth': val_truth.astype(int),
                  'probability': val_prob}).to_csv('results/validation_classifier.csv', index=False)
    selection = {'regression': best, 'validation_baselines': val_baselines,
                 'classifier': classifier_summary, 'probability_threshold': threshold,
                 'anomaly_rule': {'median': median, 'scale_mad': scale, 'robust_threshold': 3.5,
                                  'lower_kw': median-3.5*scale, 'upper_kw': median+3.5*scale,
                                  'pos_weight': pos_weight, 'train_window_positives': positive},
                 'validation_classifier_at_05': binary_metrics(val_truth, val_prob >= 0.5),
                 'validation_classifier_selected': binary_metrics(val_truth, val_prob >= threshold)}
    # Этот файл фиксируется до вычисления каких-либо test-метрик.
    save_json('results/selection_before_test.json', selection)
    selection_sha = hashlib.sha256(Path('results/selection_before_test.json').read_bytes()).hexdigest()
    model = make_model(best)
    model.load_state_dict(torch.load(f"weights/{best['name']}.pt", weights_only=True))
    test_ids = ids['test']
    test_loader = make_loader(*make_windows(scaled, test_ids, best['window']))
    p, y = predict(model, test_loader)
    p, y = p*std+mean, y*std+mean
    test = {best['name']: regression_metrics(y, p),
            'last_value': regression_metrics(y, values[test_ids-1]),
            'previous_day': regression_metrics(y, values[test_ids-24])}
    class_test = make_loader(*make_windows(scaled, test_ids, 48, labels))
    prob, truth = predict(classifier, class_test, probability=True)
    prediction = prob >= threshold
    out = pd.DataFrame({'timestamp': frame.index[test_ids], 'actual_kw': y, 'forecast_kw': p,
                        'last_value_kw': values[test_ids-1], 'previous_day_kw': values[test_ids-24],
                        'anomaly_truth': truth.astype(int), 'anomaly_probability': prob,
                        'anomaly_prediction': prediction.astype(int)})
    out.to_csv('results/test_predictions.csv', index=False)
    metrics = {'regression_test': test, 'classifier_test': binary_metrics(truth, prediction),
               'always_normal_test': binary_metrics(truth, np.zeros_like(truth)),
               'previous_hour_anomaly_test': binary_metrics(truth, labels[test_ids-1]),
               'positive_rates': {k: {'positive': int(labels[v].sum()), 'total': len(v),
                                      'rate': float(labels[v].mean())} for k, v in ids.items()},
               'selection_file_sha256': selection_sha,
               'test_model_passes': {'regression': 1, 'classifier': 1}}
    save_json('results/metrics.json', metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
