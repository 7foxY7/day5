"""Проверить сохранённые результаты, не открывая test моделью повторно."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_setup import load_series, make_windows, robust_bounds, train_scaler
from run_experiments import make_model
from training import binary_metrics, choose_threshold, make_loader, predict, regression_metrics, seed_everything


def close(actual, expected):
    assert np.isclose(actual, expected, rtol=2e-5, atol=1e-6), (actual, expected)


def main():
    r = Path('results')
    protocol = json.loads((r / 'protocol.json').read_text())
    selected = json.loads((r / 'selection_before_test.json').read_text())
    metrics = json.loads((r / 'metrics.json').read_text())
    quality = json.loads((r / 'data_quality.json').read_text())
    assert hashlib.sha256(Path('series.csv').read_bytes()).hexdigest() == quality['series_sha256']
    assert hashlib.sha256((r / 'selection_before_test.json').read_bytes()).hexdigest() == metrics['selection_file_sha256']
    frame, values, observed = load_series()
    mean, std = train_scaler(values, observed, protocol['train_end_exclusive'])
    close(mean, protocol['scaler']['mean']); close(std, protocol['scaler']['std'])
    scaled = (values - mean) / std
    val_ids = np.array(protocol['splits']['validation']['target_ids'])
    rows = pd.read_csv(r / 'experiments.csv')
    for row in rows.to_dict('records'):
        history = pd.read_csv(r / f"{row['name']}_history.csv")
        assert int(history.loc[history.val_loss.idxmin(), 'epoch']) == row['best_epoch']
        close(history.val_loss.min(), row['best_val_loss'])
        seed_everything()
        model = make_model(row)
        model.load_state_dict(torch.load(f"weights/{row['name']}.pt", weights_only=True))
        assert sum(p.numel() for p in model.parameters()) == row['parameters']
        pred, truth = predict(model, make_loader(*make_windows(scaled, val_ids, row['window'])))
        for key, value in regression_metrics(truth * std + mean, pred * std + mean).items():
            close(value, row[f'val_{key}'])
    assert rows.loc[rows.best_val_loss.idxmin(), 'name'] == selected['regression']['name']
    val = pd.read_csv(r / 'validation_classifier.csv')
    close(choose_threshold(val.probability.to_numpy(), val.truth.to_numpy()), selected['probability_threshold'])
    hist = pd.read_csv(r / 'classifier_history.csv')
    assert int(hist.loc[hist.val_loss.idxmin(), 'epoch']) == selected['classifier']['best_epoch']
    pred = pd.read_csv(r / 'test_predictions.csv', parse_dates=['timestamp'])
    test_ids = np.array(protocol['splits']['test']['target_ids'])
    assert len(pred) == len(test_ids)
    np.testing.assert_array_equal(pred.timestamp.to_numpy(), frame.index[test_ids].to_numpy())
    np.testing.assert_allclose(pred.actual_kw, values[test_ids], atol=1e-6)
    for name, column in [(selected['regression']['name'], 'forecast_kw'),
                         ('last_value', 'last_value_kw'), ('previous_day', 'previous_day_kw')]:
        for key, value in regression_metrics(pred.actual_kw, pred[column]).items():
            close(value, metrics['regression_test'][name][key])
    median, scale = robust_bounds(values[:protocol['train_end_exclusive']])
    np.testing.assert_array_equal(pred.anomaly_truth, (np.abs(values[test_ids]-median)/scale > 3.5))
    np.testing.assert_array_equal(pred.anomaly_prediction, pred.anomaly_probability >= selected['probability_threshold'])
    for key, value in binary_metrics(pred.anomaly_truth, pred.anomaly_prediction).items():
        close(value, metrics['classifier_test'][key])
    for split in protocol['splits'].values():
        assert len(split['target_ids']) == split['targets']
    assert metrics['test_model_passes'] == {'regression': 1, 'classifier': 1}
    print('PASS: source and selection hashes; train-only scaler; all 8 regression checkpoints on validation;')
    print('best epochs; selection rule; validation probability threshold; timestamps; saved test predictions;')
    print('MAE/RMSE; anomaly labels; confusion matrix; precision/recall/F1; split counts.')
    print('No model inference on test was repeated by this check.')


if __name__ == '__main__':
    main()
