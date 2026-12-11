"""Графики по сохранённым результатам; без повторного обучения."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    root = Path('results')
    protocol = json.loads((root / 'protocol.json').read_text())
    selected = json.loads((root / 'selection_before_test.json').read_text())
    metrics = json.loads((root / 'metrics.json').read_text())
    series = pd.read_csv('series.csv', parse_dates=['timestamp'])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(series.timestamp, series.value, lw=.5, color='#36688d')
    for key, color in [('validation', '#e3b04b'), ('test', '#86b29c')]:
        split = protocol['splits'][key]
        ax.axvspan(pd.Timestamp(split['first_target']), pd.Timestamp(split['last_target']),
                   alpha=.25, color=color, label=key)
    ax.axhline(selected['anomaly_rule']['upper_kw'], color='#b95050', ls='--', lw=1, label='Train anomaly upper bound')
    ax.set(title='Household active power: January–June 2008', ylabel='Hourly mean power (kW)')
    ax.legend(loc='upper right', fontsize=8)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(root / 'series_split.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, color in [('RNN-0', '#36688d'), ('LSTM-0', '#c77538')]:
        h = pd.read_csv(root / f'{name}_history.csv')
        axes[0].plot(h.epoch, h.train_loss, '--', label=f'{name} train', color=color)
        axes[0].plot(h.epoch, h.val_loss, label=f'{name} val', color=color)
    best = selected['regression']['name']
    h = pd.read_csv(root / f'{best}_history.csv')
    axes[1].plot(h.epoch, h.train_loss, label='Train')
    axes[1].plot(h.epoch, h.val_loss, label='Validation')
    axes[1].axvline(selected['regression']['best_epoch'], color='gray', ls=':', label='Best checkpoint')
    for ax, title in zip(axes, ['Same conditions: RNN vs LSTM', f'Selected: {best}']):
        ax.set(title=title, xlabel='Epoch', ylabel='MSE (standardized target)'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(root / 'learning_curves.png', dpi=160); plt.close(fig)

    experiments = pd.read_csv(root / 'experiments.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, field, title in zip(axes, ['val_MAE', 'seconds'], ['Validation MAE (kW)', 'Training time (seconds)']):
        ax.barh(experiments.name, experiments[field], color=['#c77538' if n == best else '#36688d' for n in experiments.name])
        ax.invert_yaxis(); ax.set_xlabel(title); ax.grid(axis='x', alpha=.2)
    fig.tight_layout(); fig.savefig(root / 'experiments.png', dpi=160); plt.close(fig)

    pred = pd.read_csv(root / 'test_predictions.csv', parse_dates=['timestamp'])
    early = pred.iloc[:300]
    fig, ax = plt.subplots(figsize=(11, 4))
    for col, label, color in [('actual_kw', 'Actual', '#333333'), ('forecast_kw', best, '#c77538'), ('last_value_kw', 'Last-value baseline', '#36688d')]:
        ax.plot(early.timestamp, early[col], label=label, color=color, lw=1, alpha=.85)
    ax.set(title='One-hour forecast: first 300 test hours', ylabel='Hourly mean power (kW)')
    ax.legend(); ax.grid(alpha=.2); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(root / 'test_forecast.png', dpi=160); plt.close(fig)

    c = metrics['classifier_test']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    matrix = [[c['TN'], c['FP']], [c['FN'], c['TP']]]
    axes[0].imshow(matrix, cmap='Blues')
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, matrix[i][j], ha='center', va='center', fontsize=18,
                         color='white' if matrix[i][j] > max(c.values())/2 else 'black')
    axes[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'], xlabel='Predicted', ylabel='True', title='Test confusion matrix')
    h = pd.read_csv(root / 'classifier_history.csv')
    axes[1].plot(h.epoch, h.train_loss, label='Train'); axes[1].plot(h.epoch, h.val_loss, label='Validation')
    axes[1].set(title='Classifier loss', xlabel='Epoch', ylabel='Weighted BCE'); axes[1].legend(); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(root / 'classification.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    main()
