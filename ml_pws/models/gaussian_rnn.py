import torch
import torch.nn as nn
import torch.distributions as D


class _GaussianLSTMCore(nn.Module):
    """LSTM backbone shared by GaussianRNN and ConditionalGaussianRNN.

    Expects input already prepared as (batch, seq, features) and returns
    (dist, hc) where dist is a torch.distributions object with batch shape
    (batch, seq) and event shape (output_size,).

    When rank=0 (default) the distribution is Independent(Normal(...), 1).
    When rank>0 it is LowRankMultivariateNormal with covariance
        Σ = W @ W^T + diag(exp(log_diag)),  W shape (..., output_size, rank).
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float = 0.1,
        rank: int = 0,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_size = output_size
        self.rank = rank
        n_out = 2 * output_size + output_size * rank  # mean, log_diag, [cov_factor]
        self.output_layer = nn.Linear(hidden_size, n_out)
        self.skip = nn.Linear(input_size, n_out, bias=False)
        nn.init.zeros_(self.skip.weight)
        if rank > 0:
            # small initialisation so covariance starts near-diagonal
            nn.init.normal_(self.output_layer.weight[2 * output_size :], std=0.01)
            nn.init.zeros_(self.output_layer.bias[2 * output_size :])

    def forward(
        self,
        x: torch.Tensor,
        hc: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[D.Distribution, tuple[torch.Tensor, torch.Tensor]]:
        lstm_out, (h_n, c_n) = self.lstm(x, hc)
        out = self.output_layer(lstm_out) + self.skip(x)
        mean = out[..., : self.output_size]
        log_diag = out[..., self.output_size : 2 * self.output_size]
        if self.rank == 0:
            std = (log_diag * 0.5).exp()
            dist = D.Independent(D.Normal(mean, std), 1)
        else:
            cov_flat = out[..., 2 * self.output_size :]
            cov_factor = cov_flat.view(*cov_flat.shape[:-1], self.output_size, self.rank)
            dist = D.LowRankMultivariateNormal(
                loc=mean,
                cov_factor=cov_factor,
                cov_diag=log_diag.exp(),
            )
        return dist, (h_n, c_n)


class GaussianRNN(nn.Module):
    """Autoregressive Gaussian RNN modelling p(x).

    Args:
        features:    dimensionality of x.
        hidden_size: LSTM hidden state size.
        num_layers:  number of stacked LSTM layers.
        dropout:     dropout probability (applied between layers).
        rank:        rank of the low-rank covariance factor.  rank=0 (default)
                     gives an Independent(Normal, 1) distribution (diagonal
                     Gaussian); rank>0 gives LowRankMultivariateNormal with
                     covariance Σ = W W^T + diag(d).

    forward(x) returns a torch.distributions.Distribution with batch shape
    (batch, seq) and event shape (features,).
    """

    def __init__(
        self,
        features: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.2,
        rank: int = 0,
    ):
        super().__init__()
        self._core = _GaussianLSTMCore(
            features, features, hidden_size, num_layers, dropout, rank=rank
        )

    def forward(self, x: torch.Tensor) -> D.Distribution:
        # shift right so each step predicts the next value
        x = x.roll(1, dims=1)  # (batch, seq, features)
        x[:, 0, :] = 0.0
        dist, _ = self._core(x)
        return dist

    def log_probability(self, x: torch.Tensor) -> torch.Tensor:
        """Log p(x) per timestep, shape (batch, seq)."""
        return self(x).log_prob(x)


class ConditionalGaussianRNN(nn.Module):
    """Autoregressive conditional Gaussian RNN modelling p(x | s).

    Args:
        input_features:  dimensionality of the stimulus s.
        output_features: dimensionality of the observation x.
        hidden_size:     LSTM hidden state size.
        num_layers:      number of stacked LSTM layers.
        dropout:         dropout probability (applied between layers).
        rank:            rank of the low-rank covariance factor.  rank=0 (default)
                         gives an Independent(Normal, 1) distribution (diagonal
                         Gaussian); rank>0 gives LowRankMultivariateNormal with
                         covariance Σ = W W^T + diag(d).

    forward(s, x) returns a torch.distributions.Distribution with batch shape
    (batch, seq) and event shape (output_features,).
    """

    def __init__(
        self,
        input_features: int,
        output_features: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.2,
        rank: int = 0,
    ):
        super().__init__()
        self._core = _GaussianLSTMCore(
            input_features + output_features,
            output_features,
            hidden_size,
            num_layers,
            dropout,
            rank=rank,
        )
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, s: torch.Tensor, x: torch.Tensor) -> D.Distribution:
        x = x.roll(1, dims=1)  # (batch, seq, output_features), shifted right
        x[:, 0, :] = 0.0
        dist, _ = self._core(torch.cat([s, x], dim=2))
        return dist

    def step(
        self,
        s_t: torch.Tensor,
        x_t: torch.Tensor,
        x_prev: torch.Tensor,
        hc: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Single-step LSTM update and log-likelihood.

        Args:
            s_t:    (N, s_dim) stimulus at time t
            x_t:    (N, D) observation at time t (target)
            x_prev: (N, D) observation at time t-1 (autoregressive input)
            hc:     tuple of (h, c), each (N, num_layers, hidden_size) batch-first,
                    or None to use zero initial state

        Returns:
            hc_new: tuple of (h, c), each (N, num_layers, hidden_size) batch-first
            lp:     (N,) log p(x_t | s_t, x_{t-1})
        """
        inp = torch.cat([s_t, x_prev], dim=-1).unsqueeze(1)
        hc0 = (hc[0].transpose(0, 1), hc[1].transpose(0, 1)) if hc is not None else None
        dist, (h_n, c_n) = self._core(inp, hc0)
        lp = dist.log_prob(x_t.unsqueeze(1)).squeeze(1)  # (N,)
        return (h_n.transpose(0, 1), c_n.transpose(0, 1)), lp

    def log_probability(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Log p(x | s) per timestep, shape (batch, seq)."""
        return self(s, x).log_prob(x)
