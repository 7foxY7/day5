"""Один прогноз или логит из последнего скрытого состояния."""
from torch import nn


class SequenceModel(nn.Module):
    def __init__(self, cell='lstm', hidden=32, layers=1, dropout=0.0):
        super().__init__()
        if dropout and layers < 2:
            raise ValueError('Recurrent dropout requires at least two layers')
        common = dict(input_size=1, hidden_size=hidden, num_layers=layers,
                      batch_first=True, dropout=dropout)
        if cell == 'rnn':
            self.recurrent = nn.RNN(**common, nonlinearity='tanh')
        elif cell == 'lstm':
            self.recurrent = nn.LSTM(**common)
        else:
            raise ValueError(cell)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.recurrent(x)
        return self.head(out[:, -1, :])
