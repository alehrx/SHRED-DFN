"""
network.py
==========
Shallow recurrent decoder (SHRED): an LSTM encodes the window of signals, a shallow decoder maps its last hidden
state onto the scaled POD coefficients of the three fields.

The same network can also run in streaming: the LSTM reads a whole trajectory sample by sample, carrying its state,
and the decoder is applied at every sample (a recursive observer, with no window).

variance=True: the decoder also gives the log-variance of every output (a Gaussian with diagonal covariance), so the
outputs are [mean, log-variance], twice as many.

activation: of the decoder layers, 'relu' (default, the one of the paper), 'gelu' or 'tanh'.
"""
import torch
from torch import nn


ACTIVATIONS = {'relu': nn.ReLU, 'gelu': nn.GELU, 'tanh': nn.Tanh}


class SHRED(nn.Module):
    def __init__(self, n_in, n_out, hidden=64, layers=2, decoder=(350, 400), dropout=0.1, variance=False,
                 activation='relu'):
        super().__init__()
        self.variance = variance
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True)
        blocks, width = [], hidden
        for w in decoder:
            blocks += [nn.Linear(width, w), ACTIVATIONS[activation](), nn.Dropout(dropout)]
            width = w
        self.decoder = nn.Sequential(*blocks, nn.Linear(width, 2 * n_out if variance else n_out))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.decoder(h[:, -1])

    def stream(self, x, state=None):
        """Outputs at every sample of sequences x (batch, samples, inputs), from LSTM state `state` (zero if None)."""
        h, state = self.lstm(x, state)
        return self.decoder(h), state


@torch.no_grad()
def predict(net, windows, batch=512):
    """Scaled coefficients at every sample of a Windows object, as a numpy array."""
    net.eval()
    j = torch.arange(windows.n, device=windows.u.device)
    return torch.cat([net(windows(j[i:i + batch])) for i in range(0, windows.n, batch)]).cpu().numpy()
