"""Nonlinear latent factor observation model."""

import math

import torch
from torch import Tensor


class NonlinearLatentFactorModel:
    """Nonlinear latent factor benchmark model.

    A latent OU process z(t) with unit stationary variance drives d observations:

        z(t+1) = rho_z z(t) + sqrt(1 - rho_z^2) eta_z(t)    [eta_z ~ N(0,1) iid]

    with rho_z = exp(-1/tau_z).  The stimulus s(t) is supplied externally by a
    StimulusModel; this class only models the observation channel:

        x_i(t) = beta s(t) + ell exp(alpha s(t)) z(t) + sigma eps_i(t)

    where eps_i(t) ~ N(0,1) iid, independent across i and t.

    The sequential likelihood log p(x(t) | x(1:t-1), s(1:t)) is computed by
    kalman_step, which runs a scalar Kalman filter on the latent z process.
    Summing kalman_step over t gives the exact log p(x_{1:T} | s_{1:T}).

    Parameters
    ----------
    tau_z : float
        Timescale of the shared noise factor z(t). Must be > 0.
    alpha : float
        Nonlinearity: s-dependence of shared variance. alpha=0 gives a Student-t copula.
    beta : float
        Mean coupling: breaks the p(x) = p(-x) symmetry.
    ell : float
        Factor loading amplitude.
    sigma : float
        Idiosyncratic noise standard deviation. Must be > 0.
    d : int
        Number of observed components.
    """

    def __init__(
        self,
        tau_z: float,
        alpha: float,
        beta: float,
        ell: float,
        sigma: float,
        d: int,
    ) -> None:
        if tau_z <= 0:
            raise ValueError(f"tau_z must be positive, got {tau_z}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")

        self.tau_z = tau_z
        self.alpha = alpha
        self.beta = beta
        self.ell = ell
        self.sigma = sigma
        self.d = d
        self.rho_z = math.exp(-1.0 / tau_z)

    def simulate(self, s: Tensor, device=None):
        """Sample z and x given an external stimulus trajectory s.

        Parameters
        ----------
        s : Tensor, shape (N, T)

        Returns
        -------
        x : Tensor, shape (N, T, d)
        z : Tensor, shape (N, T)
        """
        N, T = s.shape
        if device is None:
            device = s.device

        rho_z = self.rho_z
        noise_z = math.sqrt(1.0 - rho_z ** 2)

        z = torch.zeros(N, T, device=device)
        z[:, 0] = torch.randn(N, device=device)
        for t in range(1, T):
            z[:, t] = rho_z * z[:, t - 1] + noise_z * torch.randn(N, device=device)

        factor_scale = self.ell * torch.exp(self.alpha * s)  # (N, T)
        x = (
            self.beta * s.unsqueeze(-1)                              # mean
            + factor_scale.unsqueeze(-1) * z.unsqueeze(-1)          # shared factor
            + self.sigma * torch.randn(N, T, self.d, device=device)  # idiosyncratic
        )
        return x, z

    def kalman_step(
        self,
        x_t: Tensor,    # (N, d)
        s_t: Tensor,    # (N,)
        z_hat: Tensor,  # (N,) — posterior mean of z at previous step
        v: Tensor,      # (N,) — posterior variance of z at previous step
    ) -> tuple[Tensor, Tensor, Tensor]:
        """One Kalman filter step for the latent z process.

        Predicts z(t) from the previous posterior, conditions on x(t) given s(t),
        and returns the innovation log-likelihood and updated posterior.

        Computes log p(x(t) | x(1:t-1), s(1:t)) — the correct sequential
        likelihood for the particle filter.  Summing over t recovers the exact
        log p(x_{1:T} | s_{1:T}).

        Parameters
        ----------
        x_t   : Tensor, shape (N, d)
        s_t   : Tensor, shape (N,)
        z_hat : Tensor, shape (N,) — posterior mean E[z(t-1) | x(1:t-1), s(1:t-1)]
        v     : Tensor, shape (N,) — posterior variance Var[z(t-1) | x(1:t-1), s(1:t-1)]

        Returns
        -------
        log_prob  : Tensor, shape (N,)
        z_hat_new : Tensor, shape (N,)
        v_new     : Tensor, shape (N,)
        """
        sigma2 = self.sigma ** 2
        d = self.d

        # Predict z(t) | x(1:t-1), s(1:t-1)
        v_pred     = self.rho_z ** 2 * v + (1.0 - self.rho_z ** 2)  # (N,)
        z_hat_pred = self.rho_z * z_hat                               # (N,)

        # Factor scale c_t = ell * exp(alpha * s_t)
        c = self.ell * torch.exp(self.alpha * s_t)  # (N,)

        # Innovation: e = x_t - (beta*s_t + c_t*z_hat_pred) * 1_d
        mu_pred = self.beta * s_t.unsqueeze(-1) + (c * z_hat_pred).unsqueeze(-1)  # (N, d)
        e = x_t - mu_pred  # (N, d)

        # Innovation covariance S = c^2 v_pred 1_d 1_d^T + sigma^2 I_d
        # Handled via Woodbury + matrix determinant lemma
        v2_eff = c ** 2 * v_pred                    # (N,)
        e_sum  = e.sum(dim=-1)                       # (N,)
        denom  = 1.0 + d * v2_eff / sigma2           # (N,)

        quad     = (e ** 2).sum(dim=-1) / sigma2 - (v2_eff / sigma2 ** 2) / denom * e_sum ** 2
        log_det  = (d - 1) * math.log(sigma2) + torch.log(sigma2 * denom)
        log_prob = -0.5 * (quad + log_det + d * math.log(2.0 * math.pi))

        # Update posterior
        z_hat_new = z_hat_pred + v_pred * c * e_sum / (sigma2 * denom)  # (N,)
        v_new     = v_pred * sigma2 / (sigma2 + d * c ** 2 * v_pred)    # (N,)

        return log_prob, z_hat_new, v_new
