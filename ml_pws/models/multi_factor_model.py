"""Nonlinear multi-factor observation model (high-dimensional benchmark)."""

import math

import torch
from torch import Tensor


def orthogonal_loadings(d: int, k: int, norm, seed: int) -> Tensor:
    """Dense random (d, k) loading matrix with orthogonal columns.

    ``norm`` is the column length: one number, or one per column.
    """
    if not 1 <= k <= d:
        raise ValueError(f"need 1 <= k <= d, got k={k}, d={d}")
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(d, k, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(gaussian)
    return (q * torch.as_tensor(norm, dtype=torch.float64)).float()


class NonlinearMultiFactorModel:
    """k latent OU processes with stimulus-dependent gains drive d observations.

        z_j(t+1) = rho_z z_j(t) + sqrt(1 - rho_z^2) eta_j(t),    rho_z = exp(-1/tau_z)
        x(t)     = sum_j w_j ell exp(u_j(t)) z_j(t) + sigma eps(t)

    with log-gains u_j = alpha_j s for a scalar stimulus, or u = A s for an
    m-dimensional stimulus and a (k, m) matrix A.

    The loading vectors w_j (columns of ``loadings``) are mutually orthogonal, with
    lengths g_j that may differ.  Projecting x(t) onto q_j = w_j / g_j gives k
    independent scalar linear-Gaussian state-space models (given s), while the
    d - k orthogonal directions are pure noise, independent of s.  Hence

    * log p(x_{1:T} | s_{1:T}) is exact, from k scalar Kalman filters, and
    * I(S; X) does not depend on d when the g_j are held fixed.

    The predictive covariance of x(t) given the past and s is rank k plus
    sigma^2 I.

    Parameters
    ----------
    tau_z : float
        Timescale of the latent factors. Must be > 0.
    alphas : k floats, or a (k, m) matrix
        Stimulus dependence of each factor's gain.
    ell : float
        Gain amplitude.
    sigma : float
        Idiosyncratic noise standard deviation. Must be > 0.
    loadings : Tensor, shape (d, k)
        Orthogonal columns.
    """

    def __init__(self, tau_z: float, alphas, ell: float, sigma: float, loadings) -> None:
        if tau_z <= 0:
            raise ValueError(f"tau_z must be positive, got {tau_z}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")

        loadings = torch.as_tensor(loadings, dtype=torch.float32)
        alphas = torch.as_tensor(alphas, dtype=torch.float32)
        if loadings.ndim != 2 or alphas.ndim not in (1, 2) or len(alphas) != loadings.shape[1]:
            raise ValueError("loadings must be (d, k) and alphas (k,) or (k, m)")
        lengths = loadings.norm(dim=0)
        cosines = (loadings / lengths).T @ (loadings / lengths)
        if not torch.allclose(cosines, torch.eye(len(alphas)), atol=1e-4):
            raise ValueError("loadings must have orthogonal columns")

        self.tau_z = tau_z
        self.alphas = alphas
        self.ell = ell
        self.sigma = sigma
        self.loadings = loadings
        self.d, self.k = loadings.shape
        self.gain = lengths                # (k,)
        self.basis = loadings / lengths    # (d, k), orthonormal columns
        self.vector_stimulus = alphas.ndim == 2
        self.rho_z = math.exp(-1.0 / tau_z)

    def to(self, device) -> "NonlinearMultiFactorModel":
        """Move the constant tensors to ``device`` (in place)."""
        for name in ("alphas", "loadings", "gain", "basis"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def factor_scale(self, s: Tensor) -> Tensor:
        """ell * exp(u_j), shape (..., k).

        s is (...) for a scalar stimulus and (..., m) for a vector stimulus.
        """
        alphas = self.alphas.to(s.device)
        u = s @ alphas.T if self.vector_stimulus else alphas * s.unsqueeze(-1)
        return self.ell * torch.exp(u)

    def simulate(self, s: Tensor):
        """Sample x and z given stimulus trajectories.

        Parameters
        ----------
        s : Tensor, shape (N, T), or (N, T, m) for a vector stimulus

        Returns
        -------
        x : Tensor, shape (N, T, d)
        z : Tensor, shape (N, T, k)
        """
        N, T = s.shape[:2]
        device = s.device
        noise_z = math.sqrt(1.0 - self.rho_z ** 2)

        z = torch.zeros(N, T, self.k, device=device)
        z[:, 0] = torch.randn(N, self.k, device=device)
        for t in range(1, T):
            z[:, t] = self.rho_z * z[:, t - 1] + noise_z * torch.randn(N, self.k, device=device)

        x = (self.factor_scale(s) * z) @ self.loadings.to(device).T
        x = x + self.sigma * torch.randn(N, T, self.d, device=device)
        return x, z

    def kalman_step(
        self,
        x_t: Tensor,    # (N, d)
        s_t: Tensor,    # (N,) or (N, m)
        z_hat: Tensor,  # (N, k) posterior mean of z at the previous step
        v: Tensor,      # (N, k) posterior variance of z at the previous step
    ) -> tuple[Tensor, Tensor, Tensor]:
        """log p(x(t) | x(1:t-1), s(1:t)) and the updated posterior of z(t)."""
        sigma2 = self.sigma ** 2
        basis = self.basis.to(x_t.device)

        v_pred = self.rho_z ** 2 * v + (1.0 - self.rho_z ** 2)
        z_pred = self.rho_z * z_hat

        # Projected observations y = Q^T x follow y_j = h_j z_j + noise
        y = x_t @ basis                              # (N, k)
        h = self.gain.to(x_t.device) * self.factor_scale(s_t)   # (N, k)
        e = y - h * z_pred
        S = h ** 2 * v_pred + sigma2

        log_signal = -0.5 * (e ** 2 / S + torch.log(2.0 * math.pi * S)).sum(-1)
        # The d - k directions orthogonal to the loadings carry noise only
        residual = x_t - y @ basis.T
        log_noise = -0.5 * (
            (residual ** 2).sum(-1) / sigma2
            + (self.d - self.k) * math.log(2.0 * math.pi * sigma2)
        )

        z_new = z_pred + v_pred * h * e / S
        v_new = v_pred * sigma2 / S
        return log_signal + log_noise, z_new, v_new


class IndependentAR1Stimulus:
    """m independent AR(1) stimuli with a common timescale and individual variances.

    ``variances`` are the stationary variances.  As in the scalar benchmarks
    (ARMAStimulus without an initial covariance), trajectories start at s = 0,
    so the variance at step t is smaller by the factor 1 - rho^(2t).

    Implements the StimulusModel protocol.  State: (s_prev,), shape (n, m).
    """

    def __init__(self, tau: float, variances) -> None:
        variances = torch.as_tensor(variances, dtype=torch.float32)
        if tau <= 0 or variances.ndim != 1 or not (variances > 0).all():
            raise ValueError("need tau > 0 and a vector of positive variances")
        self.tau = tau
        self.variances = variances
        self.dim = len(variances)
        self.rho = math.exp(-1.0 / tau)
        self.innovation_std = torch.sqrt(variances * (1.0 - self.rho ** 2))

    def to(self, device) -> "IndependentAR1Stimulus":
        """Move the constant tensors to ``device`` (in place)."""
        self.variances = self.variances.to(device)
        self.innovation_std = self.innovation_std.to(device)
        return self

    def initial_state(self, n: int, device=None) -> tuple:
        return (torch.zeros(n, self.dim, device=device),)

    def propagate(self, state: tuple, n_steps: int) -> tuple[Tensor, tuple]:
        """Sample (n, m, n_steps) stimuli."""
        (s,) = state
        std = self.innovation_std.to(s.device)
        out = torch.empty(len(s), self.dim, n_steps, device=s.device)
        for t in range(n_steps):
            s = self.rho * s + std * torch.randn_like(s)
            out[:, :, t] = s
        return out, (s,)

    def evaluate(self, state: tuple, stimulus: Tensor) -> tuple[Tensor, tuple]:
        """Per-step log p(s_t | s_{t-1}), shape (n, n_steps)."""
        (s_prev,) = state
        previous = torch.cat([s_prev[:, :, None], stimulus[:, :, :-1]], dim=-1)
        std = self.innovation_std.to(stimulus.device)[None, :, None]
        e = (stimulus - self.rho * previous) / std
        log_probs = (-0.5 * e ** 2 - torch.log(std) - 0.5 * math.log(2.0 * math.pi)).sum(1)
        return log_probs, (stimulus[:, :, -1],)
