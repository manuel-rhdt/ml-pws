"""
Stochastic Lorenz attractor stimulus model implementing the StimulusModel protocol.

The continuous-time SDE is the classic Lorenz-63 system perturbed by additive
diagonal Brownian noise:

    dx = sigma * (y - x) dt + noise_x dW_x
    dy = (x * (rho - z) - y) dt + noise_y dW_y
    dz = (x * y - beta * z) dt + noise_z dW_z

Integration uses torchsde for vectorised, GPU-compatible SDE solving.  All three
Lorenz components are returned as the stimulus, giving a 3-dimensional stimulus
signal of shape (n, 3, n_steps).  Each component is independently normalised
using configurable per-component means and standard deviations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchsde
from torch import Tensor


class _LorenzSDE(nn.Module):
    """Lorenz-63 SDE with diagonal additive noise, suitable for torchsde.

    Follows the torchsde SDE API: noise_type="diagonal", sde_type="ito".
    The state y has shape (batch, 3) representing (x, y, z) Lorenz coordinates.
    """

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(
        self,
        sigma: float,
        rho: float,
        beta: float,
        diffusion: Tensor,
    ) -> None:
        """
        Args:
            sigma:     Lorenz σ parameter.
            rho:       Lorenz ρ parameter.
            beta:      Lorenz β parameter.
            diffusion: (3,) tensor of per-component diffusion coefficients
                       [noise_x, noise_y, noise_z].
        """
        super().__init__()
        self.sigma = sigma
        self.rho = rho
        self.beta = beta
        self.register_buffer("diffusion", diffusion)  # (3,)

    # ------------------------------------------------------------------
    # torchsde interface
    # ------------------------------------------------------------------

    def f(self, t: Tensor, y: Tensor) -> Tensor:
        """Lorenz drift; y: (batch, 3) → returns (batch, 3)."""
        xc = y[:, 0]
        yc = y[:, 1]
        zc = y[:, 2]
        dxc = self.sigma * (yc - xc)
        dyc = xc * (self.rho - zc) - yc
        dzc = xc * yc - self.beta * zc
        return torch.stack([dxc, dyc, dzc], dim=-1)

    def g(self, t: Tensor, y: Tensor) -> Tensor:
        """Constant diagonal diffusion; returns (batch, 3)."""
        return self.diffusion.unsqueeze(0).expand(y.shape[0], -1)


class StochasticLorenz(nn.Module):
    """Stochastic Lorenz-63 attractor implementing the StimulusModel protocol.

    The 3-D Lorenz SDE is integrated with torchsde (default: Euler-Maruyama).
    All three Cartesian components are returned as the multi-dimensional
    stimulus, giving shape ``(n, 3, n_steps)``.  Each component is independently
    normalised with configurable per-component means and standard deviations.

    State tuple: ``(xyz,)``
        xyz: (n, 3) — current [x, y, z] Lorenz state for each stream.

    Args:
        sigma:            Lorenz σ — controls x↔y coupling (default 10).
        rho:              Lorenz ρ — sets the divergence of y (default 28).
        beta:             Lorenz β — dissipation of z (default 8/3).
        noise_x:          Diffusion coefficient for x-component.
        noise_y:          Diffusion coefficient for y-component.
        noise_z:          Diffusion coefficient for z-component.
        dt:               Integration time step (default 0.01).
        component_means:  (3,) per-component means subtracted before scaling.
                          Defaults to ``[0., 0., 25.]``, matching the attractor
                          centre for the classic Lorenz parameters.
        component_stds:   (3,) per-component standard deviations used for
                          normalisation.  Defaults to ``[8., 9., 8.5]``.
        sde_method:       torchsde integration method (default "euler").
    """

    def __init__(
        self,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        noise_x: float = 1.0,
        noise_y: float = 1.0,
        noise_z: float = 1.0,
        dt: float = 0.01,
        component_means: list[float] | None = None,
        component_stds: list[float] | None = None,
        sde_method: str = "euler",
    ) -> None:
        super().__init__()

        self.sigma = sigma
        self.rho = rho
        self.beta = beta
        self.dt = dt
        self.sde_method = sde_method

        if component_means is None:
            component_means = [0.0, 0.0, 25.0]
        if component_stds is None:
            component_stds = [8.0, 9.0, 8.5]

        if len(component_means) != 3 or len(component_stds) != 3:
            raise ValueError("component_means and component_stds must each have length 3")
        if any(s <= 0 for s in component_stds):
            raise ValueError("All component_stds must be positive")

        means = torch.tensor(component_means, dtype=torch.float32)
        stds = torch.tensor(component_stds, dtype=torch.float32)
        self.register_buffer("_means", means)  # (3,)
        self.register_buffer("_stds", stds)    # (3,)

        diffusion = torch.tensor([noise_x, noise_y, noise_z], dtype=torch.float32)
        self._sde = _LorenzSDE(sigma, rho, beta, diffusion)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize(self, raw: Tensor) -> Tensor:
        """Normalise raw Lorenz trajectory.

        Args:
            raw: (n, 3, n_steps)

        Returns:
            normalised: (n, 3, n_steps)
        """
        means = self._means.view(1, 3, 1)
        stds = self._stds.view(1, 3, 1)
        return (raw - means) / stds

    # ------------------------------------------------------------------
    # StimulusModel protocol
    # ------------------------------------------------------------------

    def initial_state(
        self,
        n: int,
        device: torch.device | None = None,
    ) -> tuple[Tensor]:
        """Sample initial Lorenz states near the attractor.

        Points are drawn from a Gaussian centred on a typical attractor
        location (x=1, y=1, z=27 for the classic parameters) with some
        spread to scatter particles.

        Args:
            n:      total number of streams = batch_size * n_particles.
            device: target device.

        Returns:
            state: ``(xyz,)`` where xyz has shape (n, 3).
        """
        centre = torch.tensor([1.0, 1.0, 27.0], device=device)
        xyz = centre.unsqueeze(0) + torch.randn(n, 3, device=device) * 2.0
        return (xyz,)

    def propagate(
        self,
        state: tuple[Tensor],
        n_steps: int,
    ) -> tuple[Tensor, tuple[Tensor]]:
        """Advance the Lorenz SDE n_steps steps using torchsde.

        Args:
            state:   ``(xyz,)`` — current state, xyz shape (n, 3).
            n_steps: number of integration steps.

        Returns:
            stimulus: (n, 3, n_steps) — normalised [x, y, z] at each step.
            state:    updated ``(xyz,)`` containing the state after n_steps.
        """
        (xyz,) = state
        device = xyz.device
        dtype = xyz.dtype

        # Time points: 0, dt, 2*dt, …, n_steps*dt
        ts = torch.arange(n_steps + 1, dtype=dtype, device=device) * self.dt

        # torchsde.sdeint returns (n_times, batch, state_dim)
        trajectory = torchsde.sdeint(
            self._sde,
            xyz,
            ts,
            method=self.sde_method,
            dt=0.05,
        )  # (n_steps + 1, n, 3)

        # Steps 1..n_steps are the *new* states; step 0 is the current one.
        # trajectory[1:] shape: (n_steps, n, 3) → permute to (n, 3, n_steps)
        raw = trajectory[1:].permute(1, 2, 0)  # (n, 3, n_steps)
        stimulus = self._normalize(raw)

        new_xyz = trajectory[-1]  # (n, 3)
        return stimulus, (new_xyz,)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_trajectory(
        self,
        n: int,
        n_steps: int,
        device: torch.device | None = None,
        warmup: int = 1000,
    ) -> tuple[Tensor, Tensor]:
        """Generate sample trajectories from the Lorenz attractor.

        Optionally runs a warmup phase to reach the attractor before
        returning the recorded stimulus.

        Args:
            n:       number of independent trajectories.
            n_steps: length of the returned stimulus.
            device:  target device.
            warmup:  number of steps to discard as burn-in (default 1000).

        Returns:
            stimulus: (n, 3, n_steps) — normalised [x, y, z] trajectories.
            xyz:      (n, 3)          — final Lorenz state after n_steps.
        """
        state = self.initial_state(n, device=device)
        if warmup > 0:
            _, state = self.propagate(state, warmup)
        stimulus, state = self.propagate(state, n_steps)
        (xyz,) = state
        return stimulus, xyz
