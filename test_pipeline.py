import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from data_setup import load_series, make_windows, robust_bounds, target_ids, train_scaler
from models import SequenceModel
from training import binary_metrics, choose_threshold, fit, make_loader, run_epoch


def test_target_is_next_value_and_never_part_of_input():
    values = np.arange(20, dtype=np.float32)
    x, y = make_windows(values, np.array([4, 10]), 4)
    np.testing.assert_array_equal(x[0, :, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(x[1, :, 0], [6, 7, 8, 9])
    np.testing.assert_array_equal(y[:, 0], [4, 10])
    assert x.dtype == y.dtype == np.float32


def test_split_targets_disjoint_and_shared_between_lookbacks():
    values = np.arange(100, dtype=np.float32)
    observed = np.ones(100, dtype=bool)
    groups = [target_ids(values, observed, a, b, 10) for a, b in [(0, 70), (70, 85), (85, 100)]]
    assert [len(g) for g in groups] == [60, 15, 15]
    assert len(set(np.concatenate(groups))) == 90
    for window in [4, 10]:
        x, y = make_windows(values, groups[1], window)
        assert y[0, 0] == 70 and x[0, -1, 0] == 69


def test_scaler_ignores_future_values():
    values = np.arange(30, dtype=np.float32)
    mask = np.ones(30, dtype=bool)
    before = train_scaler(values, mask, 20)
    values[20:] = 1e9
    assert train_scaler(values, mask, 20) == before
    assert train_scaler(np.ones(5), np.ones(5, dtype=bool), 3) == (1, 1)


def test_missing_values_do_not_compress_time_or_create_targets(tmp_path):
    p = tmp_path / 'series.csv'
    pd.DataFrame({'timestamp': pd.date_range('2008-01-01', periods=10, freq='h'),
                  'value': [1, 2, np.nan, np.nan, np.nan, np.nan, 7, 8, 9, 10]}).to_csv(p, index=False)
    frame, values, observed = load_series(p)
    assert len(values) == 10 and values[2] == 2 and np.isnan(values[5])
    assert target_ids(values, observed, 0, 10, 2).tolist() == [8, 9]
    frame.iloc[[0, 2]].reset_index().to_csv(p, index=False)
    with pytest.raises(ValueError, match='compress'):
        load_series(p)


def test_robust_anomaly_rule_and_constant_guard():
    median, scale = robust_bounds(np.array([0, 1, 2, 3, 4]))
    assert median == 2 and scale == pytest.approx(1.4826)
    with pytest.raises(ValueError, match='Constant'):
        robust_bounds(np.ones(10))


@pytest.mark.parametrize('cell,layers,dropout', [('rnn', 1, 0), ('lstm', 1, 0), ('lstm', 2, .1)])
def test_model_shapes_and_finite_gradients(cell, layers, dropout):
    model = SequenceModel(cell, hidden=4, layers=layers, dropout=dropout)
    output = model(torch.randn(3, 8, 1))
    assert output.shape == (3, 1)
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_single_layer_dropout_rejected():
    with pytest.raises(ValueError, match='two layers'):
        SequenceModel(dropout=.1)


def test_eval_loss_is_sample_weighted_with_partial_batch():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = make_loader(np.zeros((3, 1), dtype=np.float32),
                         np.array([[1], [1], [4]], dtype=np.float32), 2)
    assert run_epoch(model, loader, nn.MSELoss()) == pytest.approx(6)
    assert model.weight.grad is None and not model.training


def test_best_checkpoint_is_copy_and_true_minimum(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'weights').mkdir()
    (tmp_path / 'results').mkdir()
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    vals = iter([1.0, .8, .8001, .79999, .9, 1.0])
    def fake_epoch(m, loader, loss_fn, optimizer=None):
        if optimizer is not None:
            with torch.no_grad():
                m.weight.add_(1)
            return 0.1
        return next(vals)
    monkeypatch.setattr('training.run_epoch', fake_epoch)
    result = fit(model, None, None, 'small', max_epochs=6, patience=8)
    assert result['best_epoch'] == 4
    assert model.weight.item() == 4
    assert torch.load('weights/small.pt', weights_only=True)['weight'].item() == 4


def test_confusion_matrix_and_threshold_use_validation_only():
    metrics = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert [metrics[k] for k in ['TP', 'FP', 'TN', 'FN']] == [1, 1, 1, 1]
    assert metrics['precision'] == metrics['recall'] == metrics['F1'] == .5
    assert choose_threshold(np.array([.8, .7, .2, .1]), np.array([1, 1, 0, 0])) == .5
    assert binary_metrics([0, 1], [0, 0])['F1'] == 0
    with pytest.raises(ValueError, match='both classes'):
        choose_threshold(np.array([.2, .3]), np.array([0, 0]))
