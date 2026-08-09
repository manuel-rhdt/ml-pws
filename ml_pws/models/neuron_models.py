import os

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr

import lightning as L

TAU = 50e-3
OMEGA_0 = 9.42


class StochasticHarmonicOscillator(nn.Module):
    """Stochastic harmonic oscillator: dy = Ay dt + b dW.

    State y = (position, velocity). The precomputed discrete transition matrix
    Phi and the lower-triangular Cholesky factor L_chol of the process noise
    covariance are stored as nn.Parameters (requires_grad=False) so they appear
    in state_dict and can be restored via load_state_dict.
    """

    Phi: nn.Parameter
    L_chol: nn.Parameter

    def __init__(self, omega_0=OMEGA_0, tau=TAU, dt=1e-2):
        super().__init__()

        self.omega_0 = float(omega_0)
        self.tau = float(tau)
        self.dt = float(dt)

        A = torch.tensor(
            [[0.0, 1.0], [-(omega_0**2), -1 / tau]],
            dtype=torch.float32,
        )

        # Precompute discrete transition matrix Phi = e^{A dt} and the
        # lower-triangular Cholesky factor of the process noise covariance Q.
        Phi = torch.linalg.matrix_exp(A * dt)
        Sigma = torch.diag(torch.tensor([1.0, omega_0**2], dtype=torch.float32))
        Q = Sigma - Phi @ Sigma @ Phi.T
        self.Phi = nn.Parameter(Phi, requires_grad=False)
        self.L_chol = nn.Parameter(torch.linalg.cholesky(Q), requires_grad=False)

    def initial_state(
        self,
        n: int,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor]:
        """Sample from the stationary distribution N(0, Σ) where Σ = diag(1, ω₀²).

        Args:
            n: total number of streams = batch_size * n_particles

        Returns:
            state: 1-tuple containing y of shape (n, 2)
        """
        sigma = torch.tensor([1.0, self.omega_0], dtype=torch.float32, device=device)
        return (torch.randn(n, 2, device=device) * sigma,)

    def propagate(self, state: tuple, n_steps: int) -> tuple[torch.Tensor, tuple]:
        """Advance the oscillator n_steps steps using the precomputed exact transition.

        The exact discrete update is:

            y_{k+1} = Phi y_k + L_chol ε_k,   ε_k ~ N(0, I)

        where Phi = e^{A dt} and L_chol is the Cholesky factor of Q = Σ − Phi Σ Phiᵀ,
        both precomputed at construction time from dt.

        Args:
            state:   1-tuple (y,) where y is (n, 2) — current oscillator states
            n_steps: number of steps to advance

        Returns:
            stimulus: (n, 1, n_steps) — position channel at each step
            state:    updated 1-tuple (y,) with y of shape (n, 2)
        """
        (y,) = state
        n = y.shape[0]
        stimuli = []
        for _ in range(n_steps):
            noise = torch.randn(n, 2, device=y.device, dtype=y.dtype) @ self.L_chol.T
            y = y @ self.Phi.T + noise
            stimuli.append(y[:, 0])  # position channel
        stimulus = torch.stack(stimuli, dim=-1).unsqueeze(1)  # (n, 1, n_steps)
        return stimulus, (y,)


class StimulusEncoder(nn.Module):
    """Causal filter bank that maps the raw stimulus to a feature sequence.

    Uses a stack of causal Conv1d+GroupNorm+GELU layers. The enc_kernel_size should
    be set large enough to cover the expected stimulus-response delay (e.g. if the
    delay is ~10 steps, enc_kernel_size >= 20 gives comfortable margin). Each output
    channel is a learned temporal filter; the resulting features are shared across all
    gated layers, which each read from them via a cheap 1x1 projection.

    During autoregressive sampling, a rolling cache of enc_pad_size raw stimulus
    values is maintained — no intermediate-layer state needs to be cached since the
    encoder is feed-forward with a fixed receptive field.
    """

    def __init__(self, hidden_size: int, enc_layers: int, enc_kernel_size: int):
        super().__init__()
        if enc_kernel_size < 2:
            raise ValueError(f"enc_kernel_size must be >= 2, got {enc_kernel_size}")
        if enc_layers < 1:
            raise ValueError(f"enc_layers must be >= 1, got {enc_layers}")
        self.enc_kernel_size = enc_kernel_size
        self.enc_layers = enc_layers
        self.pad_size = (enc_kernel_size - 1) * enc_layers

        layers: list[nn.Module] = []
        in_ch = 1
        for _ in range(enc_layers):
            layers.append(nn.Conv1d(in_ch, hidden_size, enc_kernel_size, bias=False))
            layers.append(nn.GroupNorm(1, hidden_size))
            layers.append(nn.GELU())
            in_ch = hidden_size
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        s: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            s:     (B, 1, T) raw stimulus
            cache: (B, 1, pad_size) rolling buffer of past raw stimulus values, or None

        Returns:
            features: (B, hidden_size, T)
            cache:    (B, 1, pad_size) updated cache
        """
        if cache is None:
            s_padded = F.pad(s, (self.pad_size, 0))
        else:
            s_padded = torch.cat([cache, s], dim=-1)
        new_cache = s_padded[..., -self.pad_size :]
        return self.net(s_padded), new_cache


class GatedConvBlock(nn.Module):
    """WaveNet-style gated activation block with stimulus conditioning.

    The autoregressive path uses a causal convolution over spike history.
    The stimulus conditioning uses a cheap 1x1 projection of the shared encoder
    features — temporal structure is handled once by the encoder, not re-learned
    per layer.

    Computes: tanh(W1 ★ h + V1 · f) * sigmoid(W2 ★ h + V2 · f) + h
    where ★ is causal convolution, · is 1x1 (pointwise), and f are encoder features.
    Both branches jointly see history and stimulus, matching the WaveNet gating unit.
    """

    def __init__(
        self,
        hidden_size: int,
        context_size: int,
        kernel_size: int,
        groups: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        if kernel_size < 2:
            raise ValueError(f"kernel_size must be >= 2, got {kernel_size}")
        self.pad_size: int = (kernel_size - 1) * dilation
        # Causal conv over spike history: hidden → 2*hidden (filter + gate)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size,
            groups=groups,
            dilation=dilation,
            bias=False,
        )
        # 1x1 projection of context features: context → 2*hidden (filter + gate)
        self.cond_proj = nn.Conv1d(context_size, hidden_size, 1)

        # 1x1 mixing conv before residual addition
        self.res_conv = nn.Conv1d(hidden_size, hidden_size, 1, groups=groups)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:      (B, hidden_size, T)
            s_feat: (B, context_size, T) encoder features (already temporally processed)
            cache:  (B, hidden_size, pad_size) past hidden states, or None

        Returns:
            output: (B, hidden_size, T)
            cache:  (B, hidden_size, pad_size) updated cache
        """
        residual = x

        if cache is None:
            x_padded = F.pad(x, (self.pad_size, 0))
        else:
            x_padded = torch.cat([cache, x], dim=-1)
        new_cache = x_padded[..., -self.pad_size :]

        h_gate = self.conv(x_padded)
        h_tanh = self.cond_proj(context)
        h = torch.tanh(h_tanh) * torch.sigmoid(h_gate)

        return self.res_conv(h) + residual, new_cache


class CrossNeuronInteraction(nn.Module):
    """Low-rank causal interaction between neuron streams.

    Maps raw spike history (B, N, T) → interaction features (B, interaction_rank, T)
    via a 1x1 projection followed by a causal Conv1d.  The causal padding is
    handled explicitly so that a rolling cache can be maintained during
    autoregressive sampling, exactly as StimulusEncoder does for the stimulus.
    """

    def __init__(self, n_neurons: int, interaction_rank: int, kernel_size: int):
        super().__init__()
        if kernel_size < 2:
            raise ValueError(f"kernel_size must be >= 2, got {kernel_size}")
        self.kernel_size = kernel_size
        self.pad_size = kernel_size - 1
        self.proj = nn.Conv1d(n_neurons, interaction_rank, 1, bias=False)
        self.conv = nn.Conv1d(
            interaction_rank, interaction_rank, kernel_size, bias=False
        )
        nn.init.zeros_(self.conv.weight)
        self.norm = nn.GroupNorm(1, interaction_rank)
        self.act = nn.GELU()

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:     (B, N, T) raw spike history
            cache: (B, interaction_rank, pad_size) rolling buffer, or None

        Returns:
            features: (B, interaction_rank, T)
            cache:    (B, interaction_rank, pad_size) updated cache
        """
        h = self.proj(x)  # (B, interaction_rank, T)
        if cache is None:
            h_padded = F.pad(h, (self.pad_size, 0))
        else:
            h_padded = torch.cat([cache, h], dim=-1)
        new_cache = h_padded[..., -self.pad_size :]
        return self.act(self.norm(self.conv(h_padded))), new_cache


class FactorizedSpikeCNN(nn.Module):
    """Factorized spike CNN: per-neuron autoregressive streams + cross-neuron interaction.

    Each neuron has its own independent gated conv stream (implemented via
    grouped convolutions on GatedConvBlock), matching the capacity of a
    single-neuron model.
    """

    def __init__(
        self,
        n_neurons: int,
        hidden_per_neuron: int,
        num_layers: int = 1,
        kernel_size: int = 10,
        enc_layers: int = 1,
        enc_kernel_size: int = 20,
        interaction_rank: int = 16,
    ):
        super().__init__()
        self.n_neurons = n_neurons
        self.hidden_per_neuron = hidden_per_neuron
        self.hidden_dim = hidden_per_neuron
        self.num_layers = num_layers
        self.kernel_size = kernel_size

        NH = n_neurons * hidden_per_neuron

        # filter bank of stimulus
        self.stim_encoder = StimulusEncoder(
            interaction_rank, enc_layers, enc_kernel_size
        )

        # project to per-neuron latent state
        self.projection = nn.Conv1d(n_neurons, NH, 1, groups=n_neurons)
        self.proj_norm = nn.GroupNorm(n_neurons, NH)

        # low-rank interactions between neurons
        self.interactions = CrossNeuronInteraction(
            n_neurons, interaction_rank, kernel_size
        )

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                GatedConvBlock(
                    NH,
                    2 * interaction_rank,
                    kernel_size,
                    groups=n_neurons,
                    dilation=2**i,
                )
            )

        self.skip_projs = nn.ModuleList(
            [nn.Conv1d(NH, n_neurons, 1, groups=n_neurons) for _ in range(num_layers)]
        )

    def forward(
        self,
        s: torch.Tensor,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]] | None = None,
    ):
        """
        Forward pass. Same interface as ConditionalSpikeCNN.

        Args:
            s: (B, T) stimulus
            x: (B, N, T) shifted spike history
            cache: (stim_cache, interaction_cache, layer_caches) or None

        Returns:
            log-intensities (B, N, T) and updated cache tuple.
        """
        _, n_neurons, seq_len = x.size()

        if seq_len != s.size(-1):
            raise ValueError(
                f"Sequence lengths do not match. s: {s.size(-1)} x: {seq_len}"
            )
        if n_neurons != self.n_neurons:
            raise ValueError(
                f"Wrong shape of x: {x.size()}. Expected dim 1 = {self.n_neurons}."
            )

        stim_cache, interaction_cache, layer_caches = (
            (None, None, None) if cache is None else cache
        )

        s_raw = s.unsqueeze(1).float()  # (B, 1, T)
        x = x.float()

        s_feat, new_stim_cache = self.stim_encoder(
            s_raw, stim_cache
        )  # (B, interaction_rank, T)

        h = self.proj_norm(self.projection(x))  # (B, N*H, T)

        hx, new_interaction_cache = self.interactions(
            x, interaction_cache
        )  # (B, interaction_rank, T)

        skip: torch.Tensor | None = None
        new_layer_caches: list[torch.Tensor] = []
        for i, layer in enumerate(self.layers):
            layer_cache = None if layer_caches is None else layer_caches[i]
            h, new_layer_cache = layer(h, torch.cat([s_feat, hx], dim=1), layer_cache)
            new_layer_caches.append(new_layer_cache)
            s_i = self.skip_projs[i](h)  # (B, N, T)
            skip = s_i if skip is None else skip + s_i

        output = skip  # (B, N, T)
        return output, (new_stim_cache, new_interaction_cache, new_layer_caches)

    @torch.no_grad()
    def sample(self, s: torch.Tensor):
        batch_size, seq_len = s.size()
        device = s.device

        x = torch.zeros((batch_size, self.n_neurons, seq_len), device=device)
        cache = None

        for t in range(seq_len):
            if t == 0:
                out, cache = self(s[:, [t]], x[:, :, [0]], cache)
            else:
                out, cache = self(s[:, [t]], x[:, :, [t - 1]], cache)
            log_intensity = out.squeeze(-1).clamp(-10, 10)
            x[:, :, t] = torch.poisson(log_intensity.exp())

        return x


class ConditionalSpikeCNN(nn.Module):
    def __init__(
        self,
        n_neurons: int,
        hidden_size: int,
        num_layers: int = 4,
        kernel_size: int = 8,
        dropout: float = 0.0,
        n_states: int = 1,
        rank: int = 1,
    ):
        """
        Args:
            dropout: Channel-dropout probability applied after each hidden block.
                Uses Dropout1d, which zeroes whole feature maps rather than
                individual elements: activations here are strongly correlated
                along time, so elementwise dropout is largely undone by the
                neighbouring timesteps and regularizes far more weakly.
                0.0 disables it, reproducing the previous architecture exactly.
            n_states: Number of latent population states K in the shared-gain
                mixture emission. ``1`` (the default) disables the mixture
                entirely -- no extra parameters are created and every code path
                reduces to the plain conditionally-independent Poisson model, so
                existing checkpoints load unchanged.
            rank: Rank r of the shared gain. Only used when ``n_states > 1``.

        Shared-gain mixture (``n_states > 1``)
        --------------------------------------
        Each bin the population draws a state k ~ pi_k(s, x_<t); *given* k the
        neurons are still independent Poisson, with log-rate

            log lambda_{n,k,t} = f_n(s, x_<t) + sum_r a_{n,r} g_{k,r}

        for per-neuron loadings ``a`` and per-state gains ``g``. Marginalising k
        (an exact K-term logsumexp) induces

            Cov(x_n, x_m) = Cov_k(lambda_{n,k}, lambda_{m,k})   -> noise correlations
            Var(x_n)      = mu_n + Var_k(lambda_{n,k})          -> Fano = 1 + Var_k/mu

        so the marginal emission is correlated and over-dispersed while every
        per-step conditional stays closed-form -- PWS's particle weight update
        needs only a logsumexp instead of a Poisson term, not a nested filter.

        The discreteness is a quadrature rule over a continuous gain, not a claim
        that the population has K modes: the induced covariance is
        Cov(x_n,x_m) ~ a_n . a_m Var_k(g), i.e. a rank-r shared-gain model.
        ``loadings`` start small (a mild perturbation of the Poisson solution) but
        deliberately not at zero, which is a saddle -- see the init below.
        """
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_layers = num_layers
        self.n_neurons = n_neurons
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.n_states = n_states
        self.rank = rank
        self.pad_size = (kernel_size - 1) * num_layers

        def block(in_ch: int) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.Conv1d(in_ch, hidden_size, kernel_size),
                nn.BatchNorm1d(hidden_size),
                nn.GELU(),
            ]
            if dropout > 0.0:
                layers.append(nn.Dropout1d(dropout))
            return layers

        layers = block(n_neurons + 1)
        for _ in range(num_layers - 1):
            layers += block(hidden_size)
        # No dropout before the output layer: it would inject noise straight into
        # the predicted log-intensities.
        layers.append(nn.Conv1d(hidden_size, n_neurons, 1))
        self.conv_net = nn.Sequential(*layers)
        # Index of the final 1x1 rate head inside conv_net. The mixture path needs
        # the penultimate features, so it walks conv_net up to this index rather
        # than restructuring it -- which would rename parameters and break the
        # existing checkpoints.
        self._rate_head_idx = len(layers) - 1

        if n_states > 1:
            # Conditioning the state on (s, x_<t) gives the shared gain persistence
            # without a latent: recent population activity is an observable proxy
            # for the current gain state.
            self.state_head = nn.Conv1d(hidden_size, n_states, 1)
            # Not initialised at zero: with centred gains and near-uniform pi the
            # gradient there is d log p / d a_n = (x_n - lambda_n) * E_k[g] = 0, i.e.
            # a saddle the model can only leave via the random asymmetry in
            # state_head. 0.3 starts close enough to the Poisson solution to be a
            # mild perturbation (rate modulation ~e^{+-0.45}) but clear of the saddle.
            self.loadings = nn.Parameter(torch.randn(n_neurons, rank) * 0.3)
            if rank == 1:
                gains = torch.linspace(-1.5, 1.5, n_states).unsqueeze(1)
            else:
                gains = torch.randn(n_states, rank)
            self.state_gains = nn.Parameter(gains)

    def forward(
        self,
        s: torch.Tensor,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
    ):
        """
        Forward pass of the CNN. S is the stimulus, x the neuronal outputs.
        When using this function, x needs be shifted-right wrt s. I.e.
        s = [s_0, s_1, s_2, ...]
        x = [0.0, x_0, x_1, ...]

        Expects inputs of shape (batch_size, n_neurons, time) for x and (batch_size, time) for s.
        Returns log-intensities of shape (batch_size, n_neurons, time) and an updated
        cache tensor of shape (batch_size, n_neurons+1, pad_size).
        """
        _, n_neurons, seq_len = x.size()

        if seq_len != s.size(-1):
            raise ValueError(
                f"Sequence lengths do not match. s: {s.size(-1)} x: {seq_len}"
            )

        if n_neurons != self.n_neurons:
            raise ValueError(
                f"Wrong shape of x: {x.size()}. Expected dimension 1 to be self.n_neurons={self.n_neurons}."
            )

        conv_input, cache = self._prepare(s, x, cache)
        output = self.conv_net(conv_input)  # (batch_size, n_neurons, time)
        return output, cache

    def _prepare(self, s, x, cache):
        """Build the padded conv input and the updated receptive-field cache."""
        conv_input = torch.cat([s.unsqueeze(1), x], dim=1)  # (batch_size, n_neurons+1, time)

        if cache is None:
            conv_input = F.pad(conv_input, (self.pad_size, 0), mode="constant", value=0)
        else:
            assert (
                cache.size(-1) == self.pad_size
            ), f"Cache has wrong size {cache.size(-1)}, expected {self.pad_size}"
            conv_input = torch.cat([cache, conv_input], dim=-1)
        return conv_input, conv_input[..., -self.pad_size :]

    @property
    def offsets(self) -> torch.Tensor:
        """Per-neuron log-rate offset in each state: (n_neurons, n_states)."""
        return self.loadings @ self.state_gains.T

    def forward_mixture(
        self,
        s: torch.Tensor,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
    ):
        """Like forward, but also returns the state logits: (f, logits, cache).

        Walks conv_net up to the final 1x1 rate head so the penultimate features
        can feed the state head too, leaving conv_net's parameter names untouched.
        """
        conv_input, cache = self._prepare(s, x, cache)
        h = conv_input
        for i in range(self._rate_head_idx):
            h = self.conv_net[i](h)
        return self.conv_net[self._rate_head_idx](h), self.state_head(h), cache

    def mixture_log_prob(
        self,
        f: torch.Tensor,
        logits: torch.Tensor,
        x: torch.Tensor,
        full: bool = False,
    ) -> torch.Tensor:
        """Exact per-step log p(x_t | x_<t, s_<=t), summed over neurons: (B, T).

        Expanding the Poisson log-density splits into terms that do and do not
        depend on the state k::

            sum_n log Poisson(x_n; e^{f_n + o_nk})
              = sum_n x_n f_n + sum_n x_n o_nk - sum_n e^{f_n} e^{o_nk} - sum_n log x_n!

        Only the middle two depend on k, and each is a contraction of a (B,N,T)
        tensor with the (N,K) offset matrix. Doing them with einsum keeps peak
        memory at (B,K,T) rather than materialising (B,K,N,T) -- which matters
        because PWS calls this with B = batch_size * n_particles.

        ``full`` adds the -sum_n log x_n! normaliser. It is constant in k (so it
        factors straight out of the logsumexp) and constant in the parameters,
        hence dropped for training but required for PWS, whose log-likelihoods
        must be properly normalised densities.
        """
        o = self.offsets                                   # (N, K)
        xf = x.float()
        a = (xf * f).sum(1)                                # (B, T)
        b = torch.einsum("bnt,nk->bkt", xf, o)             # (B, K, T)
        c = torch.einsum("bnt,nk->bkt", f.exp(), o.exp())  # (B, K, T)
        log_pi = torch.log_softmax(logits, dim=1)          # (B, K, T)
        lp = torch.logsumexp(log_pi + a.unsqueeze(1) + b - c, dim=1)  # (B, T)
        if full:
            lp = lp - torch.lgamma(xf + 1).sum(1)
        return lp

    def log_prob(
        self,
        s: torch.Tensor,
        x_shifted: torch.Tensor,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
        full: bool = False,
    ):
        """Neuron-summed per-step log-likelihood (B, T), for either emission model."""
        if self.n_states > 1:
            f, logits, cache = self.forward_mixture(s, x_shifted, cache)
            return self.mixture_log_prob(f, logits, x, full=full), cache
        f, cache = self(s, x_shifted, cache)
        lp = -F.poisson_nll_loss(
            f, x.float(), log_input=True, full=full, reduction="none"
        ).sum(1)
        return lp, cache

    def nll(self, s: torch.Tensor, x_shifted: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Mean NLL per neuron-bin, matching nn.PoissonNLLLoss(reduction="mean").

        Dividing the neuron-summed log-density by n_neurons puts this on exactly
        the same scale as the plain Poisson train_loss/val_loss, so mixture and
        non-mixture runs stay comparable for checkpoint selection.
        """
        lp, _ = self.log_prob(s, x_shifted, x, full=False)
        return -lp.mean() / self.n_neurons

    @torch.no_grad()
    def sample(self, s: torch.Tensor):
        """Ancestral sampling.

        With the mixture enabled a *single* state is drawn per (trial, bin) and its
        offset applied to every neuron -- that shared draw is what puts the zero-lag
        cross-neuron correlation into the samples.
        """
        batch_size, seq_len = s.size()
        device = s.device

        # output tensor: (batch_size, n_neurons, seq_len)
        x = torch.zeros((batch_size, self.n_neurons, seq_len), device=device)

        cache = None
        offsets_by_state = self.offsets.T if self.n_states > 1 else None  # (K, N)

        for t in range(seq_len):
            prev = x[:, :, [0]] if t == 0 else x[:, :, [t - 1]]
            if self.n_states > 1:
                f, logits, cache = self.forward_mixture(s[:, [t]], prev, cache)
                k = torch.distributions.Categorical(
                    logits=logits.squeeze(-1)
                ).sample()  # (batch_size,) -- one shared state for the population
                out = f.squeeze(-1) + offsets_by_state[k]
            else:
                out, cache = self(s[:, [t]], prev, cache)
                out = out.squeeze(-1)
            log_intensity = out.clamp(-10, 10)
            x[:, :, t] = torch.poisson(log_intensity.exp())

        return x


def shift_right(x):
    x = torch.roll(x, 1, dims=-1)
    x[..., 0].zero_()
    return x


class SpikeModel(L.LightningModule):
    def __init__(
        self,
        n_neurons: int,
        hidden_size: int,
        num_layers: int = 1,
        kernel_size: int | None = None,
        model_type: str = "CNN",
        lr: float = 1e-3,
        enc_layers: int = 1,
        enc_kernel_size: int = 20,
        interaction_rank: int = 64,
        rep_dataloader_idx: int = 0,
        corr_every_n_epochs: int = 5,
        dropout: float = 0.0,
        n_states: int = 1,
        rank: int = 1,
    ):
        super().__init__()
        self.save_hyperparameters()
        if kernel_size is None:
            kernel_size = 10
        if model_type == "CNN":
            self.net = ConditionalSpikeCNN(
                n_neurons,
                hidden_size,
                num_layers,
                kernel_size=kernel_size,
                dropout=dropout,
                n_states=n_states,
                rank=rank,
            )
        elif model_type == "FactorizedCNN":
            self.net = FactorizedSpikeCNN(
                n_neurons,
                hidden_size,
                num_layers,
                kernel_size=kernel_size,
                enc_layers=enc_layers,
                enc_kernel_size=enc_kernel_size,
                interaction_rank=interaction_rank,
            )
        else:
            raise ValueError(f"unsupported model type {model_type}")
        self.loss_fn = nn.PoissonNLLLoss(log_input=True)

    def _batch_nll(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Mean NLL per neuron-bin for this batch.

        Routed through net.nll when the net exposes it (the mixture emission has no
        single log-intensity to feed PoissonNLLLoss), falling back to the original
        path otherwise so FactorizedSpikeCNN is unaffected. Both branches are on the
        same per-neuron-bin scale, so val_loss stays comparable across model types.
        """
        if getattr(self.net, "n_states", 1) > 1:
            return self.net.nll(s, shift_right(x), x)
        log_intensity, _ = self.net(s, shift_right(x))
        return self.loss_fn(log_intensity, x)

    def training_step(self, batch, batch_idx):
        _, s, x = batch
        train_loss = self._batch_nll(s, x)
        self.log("train_loss", train_loss, prog_bar=True)
        return train_loss

    def _corr_epoch(self) -> bool:
        """Whether to compute the (expensive, autoregressive) correlation metric.

        Sampling the full validation stimulus dominates validation cost, so it runs
        on a coarser schedule than ``val_loss``, which is cheap and drives checkpoint
        selection.
        """
        if self.trainer.sanity_checking:
            return False
        every: int = self.hparams["corr_every_n_epochs"]  # type: ignore[index]
        last_epoch = self.current_epoch == (self.trainer.max_epochs or 0) - 1
        return every <= 1 or self.current_epoch % every == 0 or last_epoch

    def on_validation_epoch_start(self):
        self._val_s: list[torch.Tensor] = []
        self._val_x: list[torch.Tensor] = []

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        _, s, x = batch
        loss = self._batch_nll(s, x)

        # add_dataloader_idx=False keeps the metric names stable ("val_loss" rather
        # than "val_loss/dataloader_idx_0") so ModelCheckpoint's monitor still matches.
        rep_idx: int = self.hparams["rep_dataloader_idx"]  # type: ignore[index]
        if dataloader_idx == rep_idx:
            # Repeated stimulus: only used for the trial-averaged correlation metric.
            # Logged under its own name so it never drives checkpoint selection.
            self.log("rep_loss", loss, prog_bar=False, add_dataloader_idx=False)
            if self._corr_epoch():
                self._val_s.append(s.cpu())
                self._val_x.append(x.cpu())
        else:
            # Held-out block of novel stimulus: the model-selection signal.
            self.log("val_loss", loss, prog_bar=False, add_dataloader_idx=False)
        return loss

    def on_validation_epoch_end(self):
        if not self._val_s:
            return
        s = torch.cat(self._val_s)
        x = torch.cat(self._val_x)

        # compute predicted trajectory, correlation
        # x: (total_batch, n_neurons, time) → mean over batch → (n_neurons, time)
        experiment_rate = x.mean(0, dtype=torch.float64).numpy()  # (n_neurons, time)
        predicted_rate = self.net.sample(s).mean(0).cpu().numpy()  # (n_neurons, time)
        corr = pearsonr(
            predicted_rate, experiment_rate, axis=-1
        ).statistic  # pyright: ignore[reportAttributeAccessIssue]

        self.log_dict(
            {
                "corr": np.nanmean(corr),
                "predicted_rate": predicted_rate.mean(),
                "experiment_rate": experiment_rate.mean(),
            }
        )

        # Save per-neuron firing rates to CSV
        if self.logger and self.logger.log_dir is not None:
            n_neurons = experiment_rate.shape[0]
            # Transpose to (time, n_neurons) for CSV rows = time steps
            df = pd.DataFrame(
                np.column_stack([experiment_rate.T, predicted_rate.T]),
                columns=[f"experiment_rate_{i}" for i in range(n_neurons)]
                + [f"predicted_rate_{i}" for i in range(n_neurons)],
            )
            rates_dir = os.path.join(self.logger.log_dir, "rates")
            os.makedirs(rates_dir, exist_ok=True)
            df.to_csv(
                os.path.join(rates_dir, f"epoch={self.current_epoch}.csv"),
                index=False,
            )

    def configure_optimizers(self):  # type: ignore
        lr: float = self.hparams["lr"]  # type: ignore[index]
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-4)
        max_epochs: int = self.trainer.max_epochs or 100
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=lr * 1e-2
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
