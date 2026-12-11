import math

import torch
from torch import nn
import torch.nn.functional as F
import lightning as L


class LSTMEncoder(nn.Module):
    """Embedding function for contrastive estimators based on an LSTM.

    Args:
        hidden_size: LSTM hidden state size.
        num_layers:  number of stacked LSTM layers.
        dropout:     dropout applied between LSTM layers (ignored when num_layers=1).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Summarize a trajectory into one fixed-length vector

        Args:
            x: (batch_size, n, seq_len) or (batch_size, seq_len)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x.transpose(1, 2))  # (batch_size, seq_len, hidden_size)
        return out.sum(dim=1)  # (batch_size, hidden_size)


class CNNEncoder(nn.Module):
    """Causal 1-D convolutional encoder for time-series inputs.

    A stack of causal Conv1d → ELU layers with same-length output.  Causality
    is enforced by left-only padding of (kernel_size − 1) before each
    convolution, so the feature at position t depends only on time steps
    ≤ t (no look-ahead).

    Returns per-step features — no pooling is performed.  The time axis is
    preserved so that estimator critics can score each time step independently
    and sum, which is the canonical temporal-contrastive approach: it eliminates
    cross-time contamination and lets the score grow as O(T) to match the MI.

    The receptive field is (kernel_size − 1) × num_layers + 1 past time steps.

    Args:
        input_size:  number of input channels (variables per time step).
        hidden_size: channels in every conv layer; also the output feature dim.
        num_layers:  number of Conv1d layers (default 3).
        kernel_size: filter width (default 3).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch = input_size
        for _ in range(num_layers):
            layers += [
                nn.ConstantPad1d((kernel_size - 1, 0), 0.0),
                nn.Conv1d(in_ch, hidden_size, kernel_size, padding=0),
                nn.ELU(),
            ]
            in_ch = hidden_size
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, input_size, seq_len) or (N, seq_len) for scalar signals.
        Returns:
            (N, hidden_size, seq_len) — per-step feature tensor.
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # treat scalar signal as single-channel
        return self.conv(x)  # (N, hidden_size, seq_len)


def randperm_derangement(N: int, device: torch.device) -> torch.Tensor:
    """Return a uniformly random permutation of ``range(N)`` with no fixed points.

    A fixed point ``perm[i] == i`` would leak a joint sample into the marginal
    term of MINE, biasing the estimate.  The expected number of fixed points in
    a plain ``randperm`` is 1, so this correction is always worth applying.
    """
    perm = torch.randperm(N, device=device)
    fixed = (perm == torch.arange(N, device=device)).nonzero(as_tuple=True)[0]
    if fixed.numel() == 1:
        swap = (fixed[0] + 1) % N
        perm[fixed[0]], perm[swap] = perm[swap].clone(), perm[fixed[0]].clone()
    elif fixed.numel() > 1:
        perm[fixed] = perm[fixed.roll(1)]
    return perm


def mine_loss(
    s: torch.Tensor,
    x: torch.Tensor,
    score_func,
    ema_et: float = 1.0,
    ema_decay: float = 0.01,
) -> tuple[torch.Tensor, float]:
    """MINE loss (Donsker-Varadhan representation).

    Minimising this loss maximises the lower bound on I(S; X):

        I(S; X) >= E_joint[T] - log(E_marginal[exp(T)])

    The exponential moving average of E[exp(T_marginal)] is used in the
    denominator of the gradient to reduce variance without biasing the
    MI estimate at convergence.

    Args:
        s:         (batch_size, seq_len) — signal samples.
        x:         (batch_size, seq_len) — observation samples.
        score_func: callable (s, x) -> (batch_size,).
        ema_et:    running EMA of E[exp(T_marginal)]; pass 1.0 initially.
        ema_decay: weight given to the current batch in the EMA update.

    Returns:
        loss:    scalar tensor (negate of the MI lower bound).
        new_ema: updated EMA value to pass back on the next call.
    """
    N = s.shape[0]

    # Joint samples: natural (s_i, x_i) pairs
    t_joint = score_func(s, x)  # (N,)

    # Marginal samples: shuffle x to break statistical dependence.
    # Use a derangement so no joint pair leaks into the marginal term.
    x_marginal = x[randperm_derangement(N, x.device)]
    t_marginal = score_func(s, x_marginal)  # (N,)

    et_mean = t_marginal.exp().mean()

    loss = -(t_joint.mean() - et_mean / ema_et)
    new_ema = (1 - ema_decay) * ema_et + ema_decay * et_mean.item()
    return loss, new_ema


def smile_loss(
    s: torch.Tensor,
    x: torch.Tensor,
    score_func,
    clip: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SMILE loss (Song & Ermon, 2020).

    SMILE replaces the unbounded exp(T) in the MINE marginal term with a
    clipped version, bounding the gradient variance without an EMA:

        I(S; X) >= E_joint[T] - log(E_marginal[clip(exp(T), exp(-τ), exp(τ))])

    Clipping T to [-τ, τ] before logsumexp is equivalent, and lets autograd
    naturally propagate zero gradient through saturated scores.  Unlike MINE,
    the training loss equals the MI lower bound — no EMA correction needed.

    The τ parameter trades bias for variance: τ → ∞ recovers the DV bound
    (MINE); smaller τ reduces variance at the cost of underestimating high MI.

    Args:
        s:          (batch_size, ...) — signal samples.
        x:          (batch_size, ...) — observation samples.
        score_func: callable (s, x) -> (batch_size,).
        clip:       τ, the symmetric clipping range for T (default 5.0).

    Returns:
        loss:   scalar tensor (negate of the MI lower bound).
        mi_est: detached MI lower-bound estimate for logging.
    """
    N = s.shape[0]

    t_joint = score_func(s, x)  # (N,)

    x_marginal = x[randperm_derangement(N, x.device)]
    t_marginal = score_func(s, x_marginal)  # (N,)

    # Clamp T to [-τ, τ] before the logsumexp.  This caps the contribution of
    # any single sample to e^τ, bounding the gradient variance to O(e^{2τ}/N).
    # Autograd gives zero gradient through scores outside [-τ, τ], which acts
    # as an implicit importance-weight trimming.
    t_clipped = t_marginal.clamp(-clip, clip).exp().mean()
    log_et = t_clipped.log()

    mi_est = t_joint.mean() - log_et
    return -mi_est, mi_est.detach()


def logmeanexp_nodiag(x: torch.Tensor) -> torch.Tensor:
    """Log-mean-exp over the N*(N-1) off-diagonal elements of an N×N matrix.

    The diagonal is masked to -inf before logsumexp so joint pairs (i==i)
    are excluded from the marginal estimate.

    Args:
        x: (N, N) score matrix F[i,j] = T(s_i, x_j).

    Returns:
        Scalar: log( (1 / N(N-1)) * Σ_{i≠j} exp(x[i,j]) ).
    """
    N = x.size(0)
    mask = torch.eye(N, dtype=torch.bool, device=x.device)
    x_nodiag = x.masked_fill(mask, float("-inf"))
    return torch.logsumexp(x_nodiag.reshape(-1), dim=0) - math.log(N * (N - 1))


def mine_matrix_loss(
    scores: torch.Tensor,
    ema_et: float,
    ema_decay: float,
) -> tuple[torch.Tensor, float]:
    """MINE loss computed from a full N×N score matrix F[i,j] = T(s_i, x_j).

    Using all N(N-1) off-diagonal pairs as marginal samples is more
    sample-efficient than drawing a single derangement (N pairs).

    Args:
        scores:    (N, N) matrix; diagonal = joint pairs, off-diag = marginal.
        ema_et:    current EMA of E[exp(T_marginal)].
        ema_decay: weight given to the current batch in the EMA update.

    Returns:
        loss:    scalar (negated MI lower bound with EMA gradient correction).
        new_ema: updated EMA value to pass back on the next call.
    """
    joint = scores.diagonal().mean()
    log_et = logmeanexp_nodiag(scores)
    et = log_et.exp()
    # EMA-corrected gradient: denominator is ema_et (constant), not et.
    # This stabilises training without biasing the MI estimate at convergence.
    # Using log(et/ema_et) here would revert to the plain DV gradient.
    loss = -(joint - et / ema_et)
    new_ema = (1 - ema_decay) * ema_et + ema_decay * et.detach().item()
    return loss, new_ema


def js_fgan_lower_bound(f: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon lower bound (Nowozin et al., 2016) from an N×N score matrix.

    JS(f) = E_joint[-softplus(-f)] - E_marginal[softplus(f)]

    Softplus saturates for large |f|, so gradients are bounded — the critic
    cannot diverge.  Used as a surrogate training objective for SMILE.
    """
    f_diag = f.diagonal()
    first_term = -F.softplus(-f_diag).mean()
    N = f.size(0)
    second_term = (F.softplus(f).sum() - F.softplus(f_diag).sum()) / (N * (N - 1))
    return first_term - second_term


def smile_matrix_loss(
    scores: torch.Tensor,
    clip: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SMILE loss computed from a full N×N score matrix F[i,j] = T(s_i, x_j).

    The clipped DV bound can diverge during training: once off-diagonal scores
    saturate at -clip (zero marginal gradient), the joint term has a constant
    gradient pushing diagonal scores up without bound.

    Fix (Song & Ermon 2020): use the JS bound as a surrogate gradient.
    Softplus saturates for large |f|, bounding gradients and preventing
    divergence.  The forward value is still the SMILE (clipped DV) estimate,
    so the MI estimate is unbiased at convergence.

    Args:
        scores: (N, N) matrix; diagonal = joint pairs, off-diag = marginal.
        clip:   τ, symmetric clipping range for T (default 5.0).

    Returns:
        loss:   scalar (negated MI; gradient through JS surrogate).
        mi_est: detached SMILE MI lower-bound estimate for logging.
    """
    # SMILE value: clipped DV (lower bias than JS, but unbounded gradient)
    joint = scores.diagonal().mean()
    f_clipped = torch.clamp(scores, -clip, clip)
    log_et = logmeanexp_nodiag(f_clipped)
    dv = joint - log_et

    # Surrogate: JS (bounded gradients via softplus saturation)
    js = js_fgan_lower_bound(scores)

    with torch.no_grad():
        dv_js = dv - js  # constant shift; no gradient

    mi = js + dv_js  # forward value = dv; gradient flows through js only
    return -mi, mi.detach()


# ---------------------------------------------------------------------------
# Score functions
# ---------------------------------------------------------------------------

def _make_mlp_encoder(
    input_dim: int, hidden_dim: int, num_layers: int
) -> nn.Sequential:
    """MLP that maps a flattened signal to a ``hidden_dim``-dimensional embedding.

    Args:
        input_dim:  flattened input length (dim * seq_len).
        hidden_dim: width of every hidden layer and the output embedding.
        num_layers: total number of Linear layers (≥ 1).

    Returns:
        nn.Sequential: (N, input_dim) → (N, hidden_dim).
    """
    layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ELU()]
    for _ in range(num_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ELU()]
    return nn.Sequential(*layers)


def _make_mlp_critic(
    input_dim: int, hidden_dim: int, num_layers: int
) -> nn.Sequential:
    """MLP that maps a concatenated pair to a scalar score.

    Args:
        input_dim:  total input dimension (e.g. dim_s + dim_x, both flattened).
        hidden_dim: width of every hidden layer.
        num_layers: total number of Linear layers (≥ 1).

    Returns:
        nn.Sequential: (N, input_dim) → (N, 1).
    """
    layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ELU()]
    for _ in range(num_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.ELU()]
    layers.append(nn.Linear(hidden_dim, 1))
    return nn.Sequential(*layers)


class _ScoreFunction(nn.Module):
    """Base class for critic score functions used in contrastive MI estimators.

    Subclasses implement ``score_matrix``, which maps a batch of (s, x) pairs
    to an N×N matrix of scores F[i,j] = T(s_i, x_j).
    """

    def score_matrix(self, _s: torch.Tensor, _x: torch.Tensor) -> torch.Tensor:
        """Return an (N, N) score matrix from flattened inputs.

        Args:
            _s: (N, dim_s * seq_len) — flattened stimulus trajectories.
            _x: (N, dim_x * seq_len) — flattened observation trajectories.

        Returns:
            (N, N) tensor; F[i, i] are joint samples, F[i, j≠i] are marginal.
        """
        raise NotImplementedError


class BilinearScore(_ScoreFunction):
    """Bilinear critic: F[i,j] = encoder_s(s_i) · encoder_x(x_j).

    Each signal is encoded independently into a ``hidden_dim``-dimensional
    embedding (O(N) cost), then all N² scores are obtained via a single matrix
    multiplication — no Python loops, O(N·hidden_dim) intermediate memory.

    Args:
        dim_s:      flattened stimulus dimension (channels × seq_len).
        dim_x:      flattened observation dimension (channels × seq_len).
        hidden_dim: embedding width for both encoders.
        num_layers: number of Linear layers in each encoder MLP.
    """

    def __init__(self, dim_s: int, dim_x: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.encoder_s = _make_mlp_encoder(dim_s, hidden_dim, num_layers)
        self.encoder_x = _make_mlp_encoder(dim_x, hidden_dim, num_layers)

    def score_matrix(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        e_s = self.encoder_s(s)
        e_x = self.encoder_x(x)
        return e_s @ e_x.T / math.sqrt(e_s.shape[-1])  # (N, N)


class RecurrentScore(_ScoreFunction):
    """Time-resolved separable critic: F[i,j] = sum_t g_t(s_i) . h_t(x_j).

    ``g`` and ``h`` are causal LSTMs with a linear read-out per time step (plus a
    linear skip from the current input, as in the Gaussian RNNs used by DoE and
    ML-PWS).  Their weights are shared across time, and the score is a sum of
    per-step terms, mirroring log p(x|s) - log p(x) = sum_t [...].

    Args:
        channels_s, channels_x: variables per time step of s and x.
        seq_len:    number of time steps.
        hidden_dim: LSTM hidden state size.
        num_layers: number of stacked LSTM layers.
        embed_dim:  size of the per-step embedding.
    """

    def __init__(
        self,
        channels_s: int,
        channels_x: int,
        seq_len: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        embed_dim: int = 32,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self.lstm_s = nn.LSTM(channels_s, hidden_dim, num_layers, batch_first=True)
        self.lstm_x = nn.LSTM(channels_x, hidden_dim, num_layers, batch_first=True)
        self.out_s = nn.Linear(hidden_dim, embed_dim)
        self.out_x = nn.Linear(hidden_dim, embed_dim)
        self.skip_s = nn.Linear(channels_s, embed_dim, bias=False)
        self.skip_x = nn.Linear(channels_x, embed_dim, bias=False)
        nn.init.zeros_(self.skip_s.weight)
        nn.init.zeros_(self.skip_x.weight)

    def _encode(self, flat, lstm, out, skip):
        # (N, channels * T) -> (N, T, channels)
        seq = flat.reshape(flat.shape[0], -1, self.seq_len).transpose(1, 2)
        hidden, _ = lstm(seq)
        return (out(hidden) + skip(seq)).flatten(1)  # (N, T * embed_dim)

    def score_matrix(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        e_s = self._encode(s, self.lstm_s, self.out_s, self.skip_s)
        e_x = self._encode(x, self.lstm_x, self.out_x, self.skip_x)
        return e_s @ e_x.T / math.sqrt(self.embed_dim)  # (N, N)


class ConcatMLPScore(_ScoreFunction):
    """Concat MLP critic: F[i,j] = MLP(concat(s_i, x_j)).

    All N² pairs are scored by a single MLP applied to the concatenation of
    each (s_i, x_j) pair.  Unlike the bilinear critic, this can represent
    asymmetric and higher-order interactions between s and x, at the cost of
    O(N²) memory for the expanded pair tensor.

    Args:
        dim_s:      flattened stimulus dimension (channels × seq_len).
        dim_x:      flattened observation dimension (channels × seq_len).
        hidden_dim: width of each hidden layer in the MLP critic.
        num_layers: total number of Linear layers (≥ 1).
    """

    def __init__(self, dim_s: int, dim_x: int, hidden_dim: int, num_layers: int):
        super().__init__()
        self.mlp = _make_mlp_critic(dim_s + dim_x, hidden_dim, num_layers)

    def score_matrix(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        N = s.shape[0]
        s_exp = s.unsqueeze(1).expand(N, N, -1)   # (N, N, dim_s)
        x_exp = x.unsqueeze(0).expand(N, N, -1)   # (N, N, dim_x)
        pairs = torch.cat([s_exp, x_exp], dim=-1)  # (N, N, dim_s + dim_x)
        return self.mlp(pairs.reshape(N * N, -1)).squeeze(-1).reshape(N, N)


# ---------------------------------------------------------------------------
# Estimator base and subclasses
# ---------------------------------------------------------------------------

class _ContrastiveEstimatorBase(L.LightningModule):
    """Shared training logic for contrastive MI estimators.

    The score function is a pluggable ``_ScoreFunction`` submodule; swap it to
    switch between bilinear and concat-MLP critics without touching any other
    code.  Subclasses supply ``training_step``, ``validation_step``, and
    ``mutual_information``.

    Args:
        score_fn:      a ``_ScoreFunction`` instance implementing ``score_matrix``.
        learning_rate: Adam learning rate (weight_decay=1e-4 applied).
    """

    def __init__(self, score_fn: _ScoreFunction, learning_rate: float):
        super().__init__()
        self.learning_rate = learning_rate
        self.score_fn = score_fn

    def _score_matrix(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Flatten inputs and delegate to the score function.

        Args:
            s: (N, dim_s, seq_len) or (N, seq_len) for scalar signals.
            x: (N, dim_x, seq_len) or (N, seq_len) for scalar signals.

        Returns:
            (N, N) score matrix; F[i, i] are joint samples, F[i, j≠i] marginal.
        """
        return self.score_fn.score_matrix(s.flatten(1), x.flatten(1))

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )


class MINEEstimator(_ContrastiveEstimatorBase):
    """MINE: Mutual Information Neural Estimator (Belghazi et al., 2018).

    Implements the Donsker-Varadhan lower bound via the full N×N score matrix:

        I(S; X) >= E_joint[T] - log(E_marginal[exp(T)])

    Args:
        score_fn:      critic score function (e.g. ``BilinearScore`` or ``ConcatMLPScore``).
        learning_rate: Adam learning rate.
        ema_decay:     weight given to the current batch in the EMA update.
    """

    def __init__(
        self,
        score_fn: _ScoreFunction,
        learning_rate: float = 1e-3,
        ema_decay: float = 0.01,
    ):
        super().__init__(score_fn, learning_rate)
        self._ema_decay = ema_decay
        # Running EMA of E[exp(T_marginal)]; persisted in checkpoints via register_buffer.
        self._ema_et: torch.Tensor
        self.register_buffer("_ema_et", torch.tensor(1.0))

    def training_step(self, batch, batch_idx):
        s, x = batch
        scores = self._score_matrix(s, x)
        loss, new_ema = mine_matrix_loss(scores, self._ema_et.item(), self._ema_decay)
        self._ema_et.fill_(new_ema)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        s, x = batch
        scores = self._score_matrix(s, x)
        mi = scores.diagonal().mean() - logmeanexp_nodiag(scores)
        self.log("val_mi", mi, prog_bar=True)
        self.log("val_loss", -mi, prog_bar=True)

    @torch.no_grad()
    def mutual_information(self, s: torch.Tensor, x: torch.Tensor) -> float:
        """Estimate I(S; X) via the DV lower bound (matrix formulation).

        Args:
            s: (N, dim_s, seq_len) — stimulus trajectories.
            x: (N, dim_x, seq_len) — observation trajectories.

        Returns:
            MI estimate in nats.
        """
        self.eval()
        scores = self._score_matrix(s, x)
        return (scores.diagonal().mean() - logmeanexp_nodiag(scores)).item()


class SMILEEstimator(_ContrastiveEstimatorBase):
    """SMILE: Smoothed Mutual Information Lower-bound Estimator (Song & Ermon, 2020).

    Implements the clipped Donsker-Varadhan lower bound via the full N×N score matrix:

        I(S; X) >= E_joint[T] - log(E_marginal[clip(exp(T), exp(-τ), exp(τ))])

    The JS bound is used as the surrogate training gradient (bounded via softplus
    saturation); the SMILE value is reported as the MI estimate.

    Args:
        score_fn:      critic score function (e.g. ``BilinearScore`` or ``ConcatMLPScore``).
        learning_rate: Adam learning rate.
        clip:          τ, symmetric clipping range for T (default 5.0).
    """

    def __init__(
        self,
        score_fn: _ScoreFunction,
        learning_rate: float = 1e-3,
        clip: float = 5.0,
    ):
        super().__init__(score_fn, learning_rate)
        self._clip = clip

    def training_step(self, batch, batch_idx):
        s, x = batch
        scores = self._score_matrix(s, x)
        loss, mi_est = smile_matrix_loss(scores, self._clip)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_mi", mi_est, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        s, x = batch
        scores = self._score_matrix(s, x)
        loss, mi_est = smile_matrix_loss(scores, self._clip)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_mi", mi_est, prog_bar=True)
        # the objective the critic is actually trained on (see smile_matrix_loss);
        # unlike the clipped estimate it can be used to select a checkpoint
        self.log("val_js_loss", -js_fgan_lower_bound(scores))

    @torch.no_grad()
    def mutual_information(self, s: torch.Tensor, x: torch.Tensor) -> float:
        """Estimate I(S; X) via the SMILE lower bound (matrix formulation).

        Args:
            s: (N, dim_s, traj_len) — stimulus trajectories.
            x: (N, dim_x, traj_len) — observation trajectories.

        Returns:
            MI lower bound in nats.
        """
        self.eval()
        _, mi_est = smile_matrix_loss(self._score_matrix(s, x), self._clip)
        return mi_est.item()


class InfoNCEEstimator(_ContrastiveEstimatorBase):
    """InfoNCE mutual information estimator (van den Oord et al., 2018 / CPC).

    Implements the N-way classification lower bound on I(S; X):

        I(S; X) >= log(N) - L_N,   L_N = E[-log(exp(f(s,x)) / sum_j exp(f(s,x_j)))]

    Args:
        score_fn:      critic score function (e.g. ``BilinearScore`` or ``ConcatMLPScore``).
        learning_rate: Adam learning rate.
    """

    def __init__(
        self,
        score_fn: _ScoreFunction,
        learning_rate: float = 1e-3,
    ):
        super().__init__(score_fn, learning_rate)

    def _info_nce_loss(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        N = s.shape[0]
        scores = self._score_matrix(s, x)  # (N, N)
        return F.cross_entropy(scores, torch.arange(N, device=s.device))

    def training_step(self, batch, batch_idx):
        s, x = batch
        loss = self._info_nce_loss(s, x)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_mi", math.log(s.shape[0]) - loss.detach(), prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        s, x = batch
        loss = self._info_nce_loss(s, x)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_mi", math.log(s.shape[0]) - loss, prog_bar=True)

    @torch.no_grad()
    def mutual_information(self, s: torch.Tensor, x: torch.Tensor) -> float:
        """Estimate I(S; X) as log(N) - L_N.

        Args:
            s: (N, dim_s, traj_len) — stimulus trajectories.
            x: (N, dim_x, traj_len) — observation trajectories.

        Returns:
            MI lower bound in nats.
        """
        self.eval()
        return math.log(s.shape[0]) - self._info_nce_loss(s, x).item()
