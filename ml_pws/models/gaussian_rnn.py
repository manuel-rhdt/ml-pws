import math

import torch
import torch.nn as nn
import torch.distributions as D


def low_rank_gaussian_log_prob(
    value: torch.Tensor,
    mean: torch.Tensor,
    log_diag: torch.Tensor,
    cov_factor: torch.Tensor,
) -> torch.Tensor:
    """log N(value; mean, W W^T + diag(exp(log_diag))).

    value, mean and log_diag have shape (..., D), cov_factor W has (..., D, rank).
    Same result as LowRankMultivariateNormal(...).log_prob(value), but without
    its error check on the Cholesky factorisation, which makes a GPU wait for
    the host at every call.  A failed factorisation gives NaN instead.
    """
    diag = log_diag.exp()
    wt_dinv = cov_factor.mT / diag.unsqueeze(-2)  # (..., rank, D)
    capacitance = wt_dinv @ cov_factor
    capacitance.diagonal(dim1=-1, dim2=-2).add_(1.0)  # I + W^T diag^-1 W
    tril, info = torch.linalg.cholesky_ex(capacitance)
    diff = value - mean
    z = torch.linalg.solve_triangular(tril, wt_dinv @ diff.unsqueeze(-1), upper=False).squeeze(-1)
    mahalanobis = (diff.square() / diag).sum(-1) - z.square().sum(-1)
    log_det = 2.0 * tril.diagonal(dim1=-1, dim2=-2).log().sum(-1) + log_diag.sum(-1)
    log_prob = -0.5 * (value.shape[-1] * math.log(2.0 * math.pi) + log_det + mahalanobis)
    return log_prob.masked_fill(info != 0, float("nan"))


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

    def _parameters_of_output(self, x, hc):
        """Run the LSTM; return mean, log_diag, cov_factor (None if rank=0), (h, c)."""
        lstm_out, (h_n, c_n) = self.lstm(x, hc)
        out = self.output_layer(lstm_out) + self.skip(x)
        mean = out[..., : self.output_size]
        log_diag = out[..., self.output_size : 2 * self.output_size]
        cov_factor = None
        if self.rank > 0:
            cov_flat = out[..., 2 * self.output_size :]
            cov_factor = cov_flat.view(*cov_flat.shape[:-1], self.output_size, self.rank)
        return mean, log_diag, cov_factor, (h_n, c_n)

    @staticmethod
    def _distribution(mean, log_diag, cov_factor) -> D.Distribution:
        if cov_factor is None:
            return D.Independent(D.Normal(mean, (log_diag * 0.5).exp()), 1)
        return D.LowRankMultivariateNormal(
            loc=mean,
            cov_factor=cov_factor,
            cov_diag=log_diag.exp(),
        )

    def forward(
        self,
        x: torch.Tensor,
        hc: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[D.Distribution, tuple[torch.Tensor, torch.Tensor]]:
        mean, log_diag, cov_factor, state = self._parameters_of_output(x, hc)
        return self._distribution(mean, log_diag, cov_factor), state

    def log_prob(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        hc: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Like forward(), but return log p(target) directly (used when filtering)."""
        mean, log_diag, cov_factor, state = self._parameters_of_output(x, hc)
        if cov_factor is None:
            return self._distribution(mean, log_diag, None).log_prob(target), state
        return low_rank_gaussian_log_prob(target, mean, log_diag, cov_factor), state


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
        # cuDNN needs a contiguous state (a no-op when it already is one)
        hc0 = tuple(v.transpose(0, 1).contiguous() for v in hc) if hc is not None else None
        lp, (h_n, c_n) = self._core.log_prob(inp, x_t.unsqueeze(1), hc0)
        lp = lp.squeeze(1)  # (N,)
        return (h_n.transpose(0, 1), c_n.transpose(0, 1)), lp

    def log_probability(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Log p(x | s) per timestep, shape (batch, seq)."""
        return self(s, x).log_prob(x)
