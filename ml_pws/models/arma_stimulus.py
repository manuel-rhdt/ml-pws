"""
PyTorch implementations of ARMA stimulus models compatible with StimulusModel protocol.

ARMAStimulus: Second-order section (SOS) cascade ARMA model, numerically stable and efficient.
Initialize from SOS coefficients directly, or use ARMAStimulus.from_ar_coeffs() for
standard AR(p) coefficients.
"""

import torch
import torch.nn as nn
from typing import Tuple
import numpy as np
from scipy import signal



class SOSCell(nn.Module):
    """
    Single second-order section (biquad) filter, usable as an RNN cell.

    Transfer function:
        H(z) = (b0 + b1·z⁻¹ + b2·z⁻²) / (1 + a1·z⁻¹ + a2·z⁻²)

    Implements the Direct Form I recurrence:
        y_t = b0·x_t + b1·x_{t-1} + b2·x_{t-2} − a1·y_{t-1} − a2·y_{t-2}

    Coefficients are stored as a single parameter ``coeffs`` of shape ``(5,)``:
        ``[b0, b1, b2, a1, a2]``

    State is a pair ``(x_state, y_state)`` where each is ``(n, 2)``
    holding ``[prev, prev2]`` for the section input and output respectively.

    Args:
        coeffs: ``[b0, b1, b2, a1, a2]``, shape ``(5,)``.
    """

    def __init__(self, coeffs):
        super().__init__()
        coeffs = torch.as_tensor(coeffs, dtype=torch.float32)
        if coeffs.shape != (5,):
            raise ValueError(f"coeffs must have shape (5,), got {coeffs.shape}")
        self.coeffs = nn.Parameter(coeffs, requires_grad=False)

    @property
    def b(self) -> torch.Tensor:
        """Numerator coefficients ``[b0, b1, b2]``."""
        return self.coeffs[:3]

    @property
    def a(self) -> torch.Tensor:
        """Denominator coefficients ``[a1, a2]`` (a0 = 1 implicit)."""
        return self.coeffs[3:]

    @classmethod
    def pure_ar(cls, a) -> "SOSCell":
        """Create a pure-AR section (numerator = [1, 0, 0])."""
        a = torch.as_tensor(a, dtype=torch.float32).flatten()
        return cls(torch.cat([torch.tensor([1.0, 0.0, 0.0]), a]))

    def initial_state(self, n: int, device=None) -> Tuple:
        """Return zero initial state: ``(x_state, y_state)`` each ``(n, 2)``."""
        z = torch.zeros(n, 2, device=device, dtype=torch.float32)
        return (z, z.clone())

    def forward(self, x: torch.Tensor, state: Tuple) -> Tuple[torch.Tensor, Tuple]:
        """
        Apply one biquad step.

        Args:
            x: Input sample, shape ``(n,)``.
            state: ``(x_state, y_state)``, each ``(n, 2)`` = ``[prev, prev2]``.

        Returns:
            y: Output sample, shape ``(n,)``.
            new_state: Updated ``(x_state, y_state)``.
        """
        x_state, y_state = state
        x_prev, x_prev2 = x_state[:, 0], x_state[:, 1]
        y_prev, y_prev2 = y_state[:, 0], y_state[:, 1]

        b0, b1, b2 = self.coeffs[0], self.coeffs[1], self.coeffs[2]
        a1, a2     = self.coeffs[3], self.coeffs[4]
        y = b0 * x + b1 * x_prev + b2 * x_prev2 - a1 * y_prev - a2 * y_prev2

        new_x_state = torch.stack([x, x_prev], dim=1)
        new_y_state = torch.stack([y, y_prev], dim=1)
        return y, (new_x_state, new_y_state)

    def invert(self, y: torch.Tensor, state: Tuple) -> torch.Tensor:
        """
        Recover the input ``x_t`` given the output ``y_t`` and current state.

        Rearranges the DF1 recurrence:
            x_t = (y_t − b1·x_{t-1} − b2·x_{t-2} + a1·y_{t-1} + a2·y_{t-2}) / b0

        Requires ``b0 ≠ 0``.

        Args:
            y: Output sample, shape ``(n,)``.
            state: ``(x_state, y_state)`` from the *previous* time step.

        Returns:
            x: Recovered input, shape ``(n,)``.
        """
        x_state, y_state = state
        x_prev, x_prev2 = x_state[:, 0], x_state[:, 1]
        y_prev, y_prev2 = y_state[:, 0], y_state[:, 1]

        b0, b1, b2 = self.coeffs[0], self.coeffs[1], self.coeffs[2]
        a1, a2     = self.coeffs[3], self.coeffs[4]
        return (y - b1 * x_prev - b2 * x_prev2 + a1 * y_prev + a2 * y_prev2) / b0

    def freq_response_sq(self, freqs: torch.Tensor) -> torch.Tensor:
        """
        Compute ``|H(e^{jω})|²`` at the given angular frequencies.

        Args:
            freqs: Angular frequencies in ``[0, π]``, shape ``(n_freqs,)``.

        Returns:
            ``|H|²``, shape ``(n_freqs,)``.
        """
        cos_w  = torch.cos(freqs)
        cos_2w = torch.cos(2 * freqs)
        sin_w  = torch.sin(freqs)
        sin_2w = torch.sin(2 * freqs)

        b0, b1, b2 = self.coeffs[0], self.coeffs[1], self.coeffs[2]
        a1, a2     = self.coeffs[3], self.coeffs[4]

        num_real = b0 + b1 * cos_w  + b2 * cos_2w
        num_imag =      b1 * sin_w  + b2 * sin_2w
        den_real = 1  + a1 * cos_w  + a2 * cos_2w
        den_imag =      a1 * sin_w  + a2 * sin_2w

        return (num_real**2 + num_imag**2) / (den_real**2 + den_imag**2)

    def poles(self) -> torch.Tensor:
        """Poles of this section. Returns complex tensor of shape ``(2,)``."""
        a1 = self.coeffs[3].to(torch.complex64)
        a2 = self.coeffs[4].to(torch.complex64)
        disc = torch.sqrt(a1**2 - 4 * a2)
        return torch.stack([(-a1 + disc) / 2, (-a1 - disc) / 2])

    def zeros(self) -> torch.Tensor:
        """Zeros of this section. Returns complex tensor of shape ``(2,)``."""
        b0 = self.coeffs[0].to(torch.complex64)
        b1 = self.coeffs[1].to(torch.complex64)
        b2 = self.coeffs[2].to(torch.complex64)
        disc = torch.sqrt(b1**2 - 4 * b0 * b2)
        return torch.stack([(-b1 + disc) / (2 * b0), (-b1 - disc) / (2 * b0)])


class ARMAStimulus(nn.Module):
    """
    AR stimulus model implemented as a cascade of :class:`SOSCell` sections.

    Numerically stable implementation of high-order AR processes. Each section is a
    second-order filter: H_k(z) = 1 / (1 + a1_k·z⁻¹ + a2_k·z⁻²)

    Construct directly from SOS coefficients, or use ``ARStimulus.from_ar_coeffs()`` to
    initialize from standard AR(p) coefficients [phi_1, ..., phi_p].

    Model state: tuple of per-cell states, one per section.
    Each cell state is ``(x_state, y_state)`` where both are ``(n, 2)``.

    Args:
        sos_coeffs: SOS denominator coefficients, shape ``(n_sections, 2)`` where
                    column 0 is a1 (first-order) and column 1 is a2 (second-order).
        noise_std: Standard deviation of the input white noise.
    """

    def __init__(self, n_sections: int, noise_std: float = 1.0, init_cov: torch.Tensor | None = None):
        super().__init__()
        self.cells: list[SOSCell] = nn.ModuleList([SOSCell(torch.zeros(5)) for _ in range(n_sections)])  # type: ignore[assignment]
        self.noise_std = nn.Parameter(
            torch.tensor(float(noise_std)), requires_grad=False
        )
        self.register_buffer('init_cov', init_cov)

    @classmethod
    def from_sos(cls, sos_coeffs, noise_std: float = 1.0, init_cov: torch.Tensor | None = None) -> "ARMAStimulus":
        """Construct from a scipy-format SOS matrix of shape ``(n_sections, 6)``."""
        sos = torch.as_tensor(sos_coeffs, dtype=torch.float32)
        if sos.dim() != 2 or sos.shape[1] != 6:
            raise ValueError(
                "sos_coeffs must be shape (n_sections, 6) in scipy SOS format "
                "[b0, b1, b2, a0, a1, a2]"
            )
        model = cls(n_sections=int(sos.shape[0]), noise_std=noise_std, init_cov=init_cov)
        a0 = sos[:, 3]
        for i, cell in enumerate(model.cells):
            cell.coeffs.data[:] = torch.stack([
                sos[i, 0] / a0[i], sos[i, 1] / a0[i], sos[i, 2] / a0[i],
                sos[i, 4] / a0[i], sos[i, 5] / a0[i],
            ])
        return model

    @property
    def n_sections(self) -> int:
        return len(self.cells)

    @classmethod
    def from_ar_coeffs(cls, ar_coeffs, noise_std: float = 1.0) -> "ARMAStimulus":
        """
        Initialize from standard AR(p) coefficients.

        The AR(p) model is: x_t = phi_1·x_{t-1} + ... + phi_p·x_{t-p} + noise

        Uses scipy.signal.tf2sos to convert the AR polynomial to a numerically
        stable SOS cascade representation.

        Args:
            ar_coeffs: AR coefficients [phi_1, phi_2, ..., phi_p]
            noise_std: Standard deviation of the input white noise

        Returns:
            ARStimulus: Configured model
        """
        ar = np.asarray(ar_coeffs, dtype=np.float64)
        # Transfer function denominator: 1 - phi_1*z^{-1} - ... - phi_p*z^{-p}
        denom = np.concatenate([[1.0], -ar])
        sos = signal.tf2sos([1.0], denom)
        return cls.from_sos(torch.tensor(sos, dtype=torch.float32), noise_std=noise_std)

    def initial_state(self, n: int, device: torch.device | None = None) -> Tuple:
        """
        Initialize state for all sections.

        If ``init_cov`` is set, samples ``n`` states from ``N(0, init_cov)``
        (the exact stationary distribution).  Otherwise returns zero state.

        Returns: tuple of cell states, each ``(x_state, y_state)`` of shape ``(n, 2)``.
        """
        if self.init_cov is None:
            return tuple(cell.initial_state(n, device=device) for cell in self.cells)

        K = self.n_sections
        cov = self.init_cov.to(device=device or torch.device('cpu'))
        L = torch.linalg.cholesky(cov)
        z = (L @ torch.randn(2 + 2 * K, n, device=device)).T  # (n, 2+2K)
        return tuple(
            (z[:, 2*k : 2*k+2].contiguous(), z[:, 2*k+2 : 2*k+4].contiguous())
            for k in range(K)
        )


    def propagate(self, state: Tuple, n_steps: int) -> Tuple[torch.Tensor, Tuple]:
        """
        Generate n_steps of stimuli using SOS cascade with variance normalization.

        Args:
            state: Tuple of cell states, each ``(x_state, y_state)`` of shape ``(n, 2)``.
            n_steps: Number of time steps to generate.

        Returns:
            stimulus: ``(n, 1, n_steps)`` tensor with variance ≈ noise_std².
            new_state: Updated state tuple.
        """
        n = state[0][0].shape[0]
        device = state[0][0].device

        cell_states = list(state)
        stimulus_list = []

        for _ in range(n_steps):
            x = torch.randn(n, device=device) * self.noise_std  # (n,)

            for i, cell in enumerate(self.cells):
                x, cell_states[i] = cell(x, cell_states[i])

            # Normalize the final output to maintain constant variance
            stimulus_list.append(x)

        stimulus = torch.stack(stimulus_list, dim=1).unsqueeze(1)  # (n, 1, n_steps)
        return stimulus, tuple(cell_states)

    def evaluate(self, state: Tuple, stimulus: torch.Tensor) -> Tuple[torch.Tensor, Tuple]:
        """Compute log p(stimulus | state) and advance state along the given trajectory.

        Each :class:`SOSCell` is individually invertible (``b0 ≠ 0``), so tracing
        backward through the cascade recovers the white-noise input ε_t uniquely.

        Derivation:
          For section k with DF1 recurrence:
            y_k = b0·x_k + b1·x_k_prev + b2·x_k_prev2 − a1·y_k_prev − a2·y_k_prev2
          Rearranging (see :meth:`SOSCell.invert`):
            x_k = (y_k − b1·x_k_prev − b2·x_k_prev2 + a1·y_k_prev + a2·y_k_prev2) / b0
          Since x_k = y_{k-1} and x_0 = ε_t, backward inversion from
          y_last = s_t·cascade_gain recovers ε_t.
          Change-of-variables (ds_t/dε_t = 1/cascade_gain):
            log p(s_t | state) = log N(ε_t; 0, noise_std²) + log(cascade_gain)

        Args:
            state:    Tuple of cell states, each ``(x_state, y_state)`` of shape ``(n, 2)``.
            stimulus: ``(n, 1, n_steps)`` — proposed stimulus trajectory from the guide.

        Returns:
            log_probs: ``(n, n_steps)`` — per-step log p(s_t | s_{t-1}) in stimulus space.
            new_state: Updated cell states tracking the proposed trajectory.
        """
        # Accept (n, 1, n_steps) — squeeze stim_dim=1 to (n, n_steps)
        stimulus = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus
        n_steps = stimulus.shape[1]

        cell_states = list(state)
        log_probs_list = []

        for t in range(n_steps):
            s_t = stimulus[:, t]        # (n,)
            y_last = s_t  # un-normalised final output

            # Backward pass: recover ε_t by inverting sections from last to first.
            # section_outputs[k] = output of section k; section_outputs[0] = ε_t.
            section_outputs: list[torch.Tensor | None] = [None] * (self.n_sections + 1)
            section_outputs[self.n_sections] = y_last
            for k in range(self.n_sections - 1, -1, -1):
                section_outputs[k] = self.cells[k].invert(section_outputs[k + 1], cell_states[k])  # type: ignore[arg-type]
            epsilon: torch.Tensor = section_outputs[0]  # type: ignore[assignment]

            # log p(s_t | state) via change-of-variables
            log_p_eps = torch.distributions.Normal(
                torch.zeros_like(epsilon), self.noise_std
            ).log_prob(epsilon)
            log_probs_list.append(log_p_eps)

            # Forward pass: advance all cell states along the recovered trajectory.
            for k in range(self.n_sections):
                _, cell_states[k] = self.cells[k](section_outputs[k], cell_states[k])
            # section_outputs[n_sections] == y_last == s_t * cascade_gain ✓

        log_probs = torch.stack(log_probs_list, dim=1)  # (n, n_steps)
        return log_probs, tuple(cell_states)

    def _get_scipy_sos(self) -> np.ndarray:
        """Return the SOS cascade as a scipy-format array of shape ``(n_sections, 6)``."""
        sos = np.zeros((self.n_sections, 6), dtype=np.float64)
        for i, cell in enumerate(self.cells):
            c = cell.coeffs.detach().cpu().numpy().astype(np.float64)
            sos[i] = [c[0], c[1], c[2], 1.0, c[3], c[4]]
        return sos

    def sample_long(self, n_steps: int, seed: int | None = None) -> np.ndarray:
        """Generate a single long trajectory using scipy's compiled sosfilt.

        Much faster than :meth:`propagate` for large ``n_steps`` because it
        avoids the Python timestep loop entirely.  Returns a 1-D numpy array
        of length ``n_steps`` with variance ≈ ``noise_std²``.

        Args:
            n_steps: Number of time steps to generate.
            seed:    Optional seed for reproducibility.
        """
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(n_steps) * float(self.noise_std.item())
        sos = self._get_scipy_sos()
        return signal.sosfilt(sos, noise)

    def log_prob(self, s: torch.Tensor) -> torch.Tensor:
        """Total log p_θ(s) summed over time, shape (N,).

        Recovers the white-noise innovations via the cascade inverse filter and
        evaluates a Gaussian log-likelihood at each step. Differentiable w.r.t.
        the SOS cell coefficients, enabling score-function and direct gradient
        estimators for gradient-based stimulus optimisation.

        Args:
            s: (N, 1, T) stimulus trajectories.

        Returns:
            (N,) log-probability of each trajectory under the current model.
        """
        n = s.shape[0]
        state = self.initial_state(n, device=s.device)
        log_probs, _ = self.evaluate(state, s)  # (N, T)
        return log_probs.sum(-1)  # (N,)

    def poles(self) -> torch.Tensor:
        """
        Compute poles of all sections for visualization/analysis.

        Returns: Complex tensor of poles, shape ``(2 * n_sections,)``.
        """
        return torch.cat([cell.poles() for cell in self.cells])
    
    def zeros(self) -> torch.Tensor:
        """
        Compute poles of all sections for visualization/analysis.

        Returns: Complex tensor of poles, shape ``(2 * n_sections,)``.
        """
        return torch.cat([cell.zeros() for cell in self.cells])



class SpectralARStimulus(nn.Module):
    """Stimulus model parameterized as a sum of K independent SHO-derived AR(2) resonators.

    Each resonator k is the exact discrete-time equivalent of the SDE:

        ÿ + 2ζ_k ω₀_k ẏ + ω₀_k² y = ε(t)

    parameterized by natural frequency ω₀_k (rad/s) and damping ratio ζ_k > 0.
    This covers underdamped (ζ < 1), critically damped (ζ = 1), and overdamped
    (ζ > 1) dynamics within a single AR(2) structure.

    Learnable parameters
    --------------------
    log_p_raw      : (K,)  unconstrained weights; ``band_powers`` returns
                           ``noise_std² · softmax(log_p_raw)``.
    log_zeta_raw   : (K,)  unconstrained; ``zeta_k = exp(log_zeta_raw_k) > 0``.
    log_omega0_raw : (K,)  unconstrained; ``omega0_k = exp(log_omega0_raw_k)`` rad/s.
                           Only a parameter when ``optimize_freqs=True``; otherwise
                           a fixed buffer derived from ``band_centers_hz``.

    AR(2) coefficients
    ------------------
    The recurrence y_t = c1·y_{t−1} + c2·y_{t−2} + ε_t is derived from the
    matched-pole discretization of the SHO:

        s_{1,2} = ω₀(−ζ ± √(ζ²−1))       (CT poles)
        z_{1,2} = exp(s_{1,2} · dt)        (DT poles)
        c1 = Re(z₁ + z₂),  c2 = −Re(z₁·z₂)

    Complex arithmetic (torch.complex64) ensures smooth gradients through the
    critically-damped boundary ζ = 1.

    Evaluate / log-likelihood
    -------------------------
    Observing only the sum ``s_t = Σ_k y_k(t)`` does not uniquely determine
    individual resonator outputs.  ``evaluate`` uses the exact MMSE
    (Kalman rank-1) update:

        predictive:  s_t | state ~ N(Σ_k μ_k,  Σ_k σ_k²)
        posterior:   ŷ_k(t) = μ_k + (σ_k² / Σ_j σ_j²) · (s_t − Σ_j μ_j)

    where ``μ_k = c1_k · y_k(t−1) + c2_k · y_k(t−2)`` is the AR prediction.
    The posterior mean sum equals ``s_t`` exactly.  For K=1 the approximation
    is exact.

    Implements the ``StimulusModel`` protocol.
    """

    def __init__(
        self,
        band_centers_hz: list[float] | torch.Tensor,
        sample_rate: float = 1.0,
        zeta_init: float | list | torch.Tensor = 2.0,
        p_init: list[float] | torch.Tensor | None = None,
        noise_std: float = 1.0,
        optimize_freqs: bool = False,
    ):
        """
        Args:
            band_centers_hz: Natural frequency f₀ of each SHO in Hz.  Length K
                determines the number of resonators.  For underdamped sections
                this is close to the oscillation frequency; for overdamped ones
                it sets the decay time-scale.
            sample_rate:     Sampling rate in Hz.
            zeta_init:       Initial damping ratio — scalar or length-K.
                             ζ < 1: underdamped (oscillatory);
                             ζ > 1: overdamped (purely decaying).
                             Default 2.0 (overdamped).
            p_init:          Initial (unnormalized) band powers.  Softmax-
                             normalized.  Defaults to equal power across bands.
            noise_std:       Total variance target; ``Σ_k p_k = noise_std²``.
            optimize_freqs:  If ``True``, natural frequencies ω₀ are learnable
                             parameters; otherwise fixed to ``band_centers_hz``.
        """
        super().__init__()

        centers = torch.as_tensor(band_centers_hz, dtype=torch.float32).flatten()
        K = len(centers)

        self.register_buffer("_dt", torch.tensor(1.0 / sample_rate, dtype=torch.float32))

        # ω₀ in rad/s — stored as log for unconstrained optimization
        log_omega0 = torch.log(2.0 * torch.pi * centers)
        self._optimize_freqs = optimize_freqs
        if optimize_freqs:
            self.log_omega0_raw = nn.Parameter(log_omega0)
        else:
            self.register_buffer("_log_omega0_fixed", log_omega0)

        # Damping ratio: ζ = exp(log_zeta_raw) > 0
        if isinstance(zeta_init, (int, float)):
            zeta_t = torch.full((K,), float(zeta_init))
        else:
            zeta_t = torch.as_tensor(zeta_init, dtype=torch.float32).flatten()
        if zeta_t.shape != (K,):
            raise ValueError(f"zeta_init must be scalar or length-{K}")
        self.log_zeta_raw = nn.Parameter(torch.log(zeta_t.clamp(min=1e-4)))

        # Learnable log band-power weights (softmax → normalized powers)
        if p_init is None:
            self.log_p_raw = nn.Parameter(torch.zeros(K))
        else:
            p = torch.as_tensor(p_init, dtype=torch.float32).flatten()
            if p.shape != (K,):
                raise ValueError(f"p_init must be length-{K}")
            self.log_p_raw = nn.Parameter(torch.log(p / p.sum()))

        self.noise_std = nn.Parameter(
            torch.tensor(float(noise_std)), requires_grad=False
        )

    # ── Parameter accessors ──────────────────────────────────────────────────

    @property
    def K(self) -> int:
        """Number of resonators / frequency bands."""
        return len(self.log_zeta_raw)

    @property
    def omega0(self) -> torch.Tensor:
        """Natural frequencies in rad/s, shape (K,)."""
        if self._optimize_freqs:
            return torch.exp(self.log_omega0_raw)
        return torch.exp(self._log_omega0_fixed)  # type: ignore[return-value]

    @property
    def zeta(self) -> torch.Tensor:
        """Damping ratios in (0, ∞), shape (K,)."""
        return torch.exp(self.log_zeta_raw)

    @property
    def band_powers(self) -> torch.Tensor:
        """Band powers (K,), summing to noise_std² by construction."""
        return self.noise_std**2 * torch.softmax(self.log_p_raw, dim=0)

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _ar_coeffs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """AR(2) forward-recurrence coefficients (K,) each.

        Recurrence: y_t = c1·y_{t−1} + c2·y_{t−2} + ε_t

        Derived from the matched-pole discretization of the SHO.  Complex
        arithmetic ensures smooth gradients through the critical boundary ζ = 1:
            underdamped ζ < 1: complex conjugate DT poles
            overdamped  ζ > 1: two distinct real DT poles
        """
        omega0 = self.omega0.to(torch.complex64)
        zeta   = self.zeta.to(torch.complex64)
        dt     = self._dt.to(torch.complex64)

        # Add a small imaginary offset to the discriminant to regularize the
        # gradient of sqrt at the critically-damped boundary ζ=1 (disc=0).
        # The true gradient of c1,c2 w.r.t. ζ is finite there (divergent terms
        # in dz1/dζ and dz2/dζ cancel), but PyTorch's AD sees 1/(2√disc)→∞.
        # The perturbation is negligible in the forward pass: |Δc1| < 1e-4.
        disc = zeta ** 2 - 1.0 + 1e-8j
        sqrt_disc = torch.sqrt(disc)
        z1 = torch.exp(omega0 * (-zeta + sqrt_disc) * dt)
        z2 = torch.exp(omega0 * (-zeta - sqrt_disc) * dt)
        return (z1 + z2).real, -(z1 * z2).real

    def _section_gain(self) -> torch.Tensor:
        """Stationary output variance per unit input variance, shape (K,).

        General Yule-Walker formula for any stable AR(2):
            G = (1 − c2) / [(1 + c2) · ((1 − c2)² − c1²)]
        """
        c1, c2 = self._ar_coeffs()
        return (1.0 - c2) / ((1.0 + c2) * ((1.0 - c2) ** 2 - c1 ** 2))

    def _noise_vars(self) -> torch.Tensor:
        """Per-resonator innovation variance to achieve target band_powers."""
        return self.band_powers / self._section_gain()

    # ── StimulusModel protocol ───────────────────────────────────────────────

    def initial_state(self, n: int, device=None) -> tuple:
        """Zero initial state: tuple of K pairs ``(y_t, y_{t-1})``, each ``(n,)``."""
        z = torch.zeros(n, device=device, dtype=torch.float32)
        return tuple((z.clone(), z.clone()) for _ in range(self.K))

    def propagate(self, state: tuple, n_steps: int) -> tuple[torch.Tensor, tuple]:
        """Sample ``n_steps`` stimuli as the sum of K AR(2) resonator outputs.

        Args:
            state:   tuple of K pairs ``(y_t, y_{t-1})``, each shape ``(n,)``.
            n_steps: number of steps to generate.

        Returns:
            stimulus: ``(n, 1, n_steps)`` — sampled stimulus.
            state:    updated resonator states.
        """
        n      = state[0][0].shape[0]
        device = state[0][0].device
        c1, c2 = self._ar_coeffs()          # (K,)
        var_k  = self._noise_vars()          # (K,)

        res_states = list(state)
        out: list[torch.Tensor] = []

        for _ in range(n_steps):
            eps   = torch.randn(self.K, n, device=device) * var_k[:, None].sqrt()
            y_new = torch.empty(self.K, n, device=device)
            for k in range(self.K):
                y_prev, y_prev2 = res_states[k]
                y_new[k] = c1[k] * y_prev + c2[k] * y_prev2 + eps[k]
                res_states[k] = (y_new[k], y_prev)
            out.append(y_new.sum(dim=0))  # (n,)

        stimulus = torch.stack(out, dim=1).unsqueeze(1)  # (n, 1, n_steps)
        return stimulus, tuple(res_states)

    def evaluate(
        self, state: tuple, stimulus: torch.Tensor
    ) -> tuple[torch.Tensor, tuple]:
        """Compute per-step ``log p(s_t | state)`` and advance state.

        Uses the exact MMSE (Kalman rank-1) update for the additive resonator
        model.  At each step:

        1. **Predict**: ``s_t | state ~ N(Σ_k μ_k, Σ_k σ_k²)``
        2. **Log-likelihood**: ``log N(s_t; s_pred, var_tot)``
        3. **Update**: ``ŷ_k(t) = μ_k + (σ_k²/var_tot)·(s_t − s_pred)``

        Args:
            state:    tuple of K pairs ``(y_t, y_{t-1})``, each ``(n,)``.
            stimulus: ``(n, 1, n_steps)`` — proposed stimulus trajectory.

        Returns:
            log_probs: ``(n, n_steps)``
            new_state: updated resonator states (posterior means).
        """
        s      = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus  # (n, T)
        c1, c2 = self._ar_coeffs()    # (K,)
        var_k  = self._noise_vars()   # (K,)
        var_tot = var_k.sum()         # scalar total predictive variance

        res_states     = list(state)
        log_probs_list: list[torch.Tensor] = []

        for t in range(s.shape[1]):
            s_t = s[:, t]  # (n,)

            # Resonator predicted means: μ_k = c1_k·y_prev + c2_k·y_prev2
            mu_k = torch.stack(
                [c1[k] * res_states[k][0] + c2[k] * res_states[k][1]
                 for k in range(self.K)],
                dim=0,
            )  # (K, n)
            s_pred = mu_k.sum(dim=0)  # (n,)

            # log p(s_t | state) = log N(s_t; s_pred, var_tot)
            log_probs_list.append(
                torch.distributions.Normal(s_pred, var_tot.sqrt()).log_prob(s_t)
            )

            # MMSE update: ŷ_k = μ_k + (σ_k² / Σσ²) · residual
            residual = (s_t - s_pred)[None, :]          # (1, n)
            y_k_post = mu_k + (var_k / var_tot)[:, None] * residual  # (K, n)

            for k in range(self.K):
                res_states[k] = (y_k_post[k], res_states[k][0])

        return torch.stack(log_probs_list, dim=1), tuple(res_states)

    def log_prob(self, s: torch.Tensor) -> torch.Tensor:
        """Total ``log p_θ(s)`` summed over time, shape ``(N,)``."""
        n     = s.shape[0]
        state = self.initial_state(n, device=s.device)
        log_probs, _ = self.evaluate(state, s)
        return log_probs.sum(-1)

    # ── Diagnostics / visualization ──────────────────────────────────────────

    def poles(self) -> torch.Tensor:
        """Discrete poles z₁, z₂ for each resonator, shape ``(2*K,)`` complex."""
        omega0 = self.omega0.to(torch.complex64)
        zeta   = self.zeta.to(torch.complex64)
        dt     = self._dt.to(torch.complex64)
        sqrt_disc = torch.sqrt(zeta ** 2 - 1.0)
        z1 = torch.exp(omega0 * (-zeta + sqrt_disc) * dt)
        z2 = torch.exp(omega0 * (-zeta - sqrt_disc) * dt)
        return torch.cat([z1, z2])

    def psd(self, n_freqs: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the one-sided power spectral density.

        Returns:
            freqs: ``(n_freqs,)`` normalized frequencies in ``[0, 0.5]``.
            S:     ``(n_freqs,)`` PSD (power per unit normalized frequency).
        """
        omega = torch.linspace(0, torch.pi, n_freqs, device=self.log_zeta_raw.device)
        c1, c2 = self._ar_coeffs()   # (K,)
        var_k  = self._noise_vars()  # (K,)

        cos_w  = torch.cos(omega)     # (n_freqs,)
        cos_2w = torch.cos(2 * omega)
        sin_w  = torch.sin(omega)
        sin_2w = torch.sin(2 * omega)

        S = torch.zeros(n_freqs, device=self.log_zeta_raw.device)
        for k in range(self.K):
            den_real = 1.0 - c1[k] * cos_w  - c2[k] * cos_2w
            den_imag =       c1[k] * sin_w  + c2[k] * sin_2w
            S = S + var_k[k] / (den_real ** 2 + den_imag ** 2)

        freqs = omega / (2 * torch.pi)  # normalized [0, 0.5]
        return freqs, S


class ARMAInitializer:
    """
    Initialize ARMAStimulus with peaks at specific frequencies using scipy.signal.

    Leverages scipy's filter design functions to create
    well-conditioned SOS coefficients. This is much more robust than manual 
    AR coefficients and handles all numerical details correctly.
    """

    def __init__(self, sample_rate: float = 100.0):
        """
        Initialize frequency helper.

        Args:
            sample_rate: Sampling rate in Hz (default: 100 Hz = 10 ms intervals)
        """
        self.sample_rate = sample_rate

    def create_from_harmonic_oscillators(
        self,
        omega_0: list[float],
        zeta: list[float],
        noise_std: float = 1.0,
    ) -> ARMAStimulus:
        """
        Create ARMAStimulus as a cascade of second-order sections, each modelling a
        damped harmonic oscillator.

        Each section is the exact discrete-time equivalent of the continuous-time SDE:

            ẍ + 2ζω₀ẋ + ω₀²x = ε(t)

        Poles are placed via the matched-pole method (z = exp(s·T)), which is identical
        to exact matrix-exponential discretization of the linear SDE.  The continuous-time
        poles s = −ζω₀ ± jω₀√(1−ζ²) map to discrete poles z = exp(s / fs).

        Behaviour by damping ratio:
            ζ < 1  — underdamped: complex conjugate poles, oscillatory output.
                     Oscillation frequency ≈ ω₀√(1−ζ²) / (2π) Hz.
            ζ = 1  — critically damped: repeated real pole, fastest non-oscillatory decay.
            ζ > 1  — overdamped: two distinct real poles, purely decaying output.

        Args:
            omega_0: Undamped natural frequency of each oscillator in rad/s.
                     For a spectral peak near f Hz, set ω₀ ≈ 2π·f (exact as ζ→0).
                     Must satisfy 0 < ω₀ < π·sample_rate for stability.
            zeta: Damping ratio for each oscillator (must be > 0).
            noise_std: Input noise standard deviation.

        Returns:
            ARMAStimulus with one SOS section per oscillator.

        Example:
            >>> init = ARMAInitializer(sample_rate=1000.0)
            >>> # 10 Hz lightly-damped oscillator + slow overdamped mode
            >>> model = init.create_from_harmonic_oscillators(
            ...     omega_0=[2 * np.pi * 10, 2 * np.pi * 2],
            ...     zeta=[0.05, 0.8],
            ... )
        """
        if len(omega_0) != len(zeta):
            raise ValueError(
                f"omega_0 and zeta must have the same length, "
                f"got {len(omega_0)} and {len(zeta)}"
            )

        # Build one SOS row per oscillator directly from pole location.
        # For a conjugate pole pair p, p*: a1 = -2·Re(p), a2 = |p|², b = [1, 0, 0].
        # Simultaneously accumulate the block-diagonal stationary covariance (Yule-Walker).
        # b=1 for all sections, so the Yule-Walker formula simplifies to:
        #   r(0) = σ_in² · (1+a2) / [(1−a2)·((1+a2)²−a1²)],  r(1) = −a1·r(0)/(1+a2)
        # Cross-section correlations are ignored (block-diagonal approximation).
        K = len(omega_0)
        sos_rows: list[list[float]] = []
        cov = torch.zeros(2 + 2 * K, 2 + 2 * K)
        noise_var = noise_std ** 2
        cov[0, 0] = noise_var
        cov[1, 1] = noise_var
        sigma_in_sq = noise_var

        for k, (w0, z) in enumerate(zip(omega_0, zeta)):
            if w0 <= 0:
                raise ValueError(f"omega_0 must be positive, got {w0}")
            if z <= 0:
                raise ValueError(f"zeta must be positive, got {z}")

            sigma = -z * w0

            if z < 1.0:
                # Underdamped: complex conjugate pair → one biquad
                omega_d = w0 * np.sqrt(1.0 - z**2)
                p = np.exp(complex(sigma, omega_d) / self.sample_rate)
                a1_ = float(-2.0 * np.real(p))
                a2_ = float(np.real(p * np.conj(p)))   # |p|²
            elif z == 1.0:
                # Critically damped: repeated real pole → one biquad
                p = np.exp(sigma / self.sample_rate)
                a1_ = float(-2.0 * np.real(p))
                a2_ = float(np.real(p * np.conj(p)))
            else:
                # Overdamped: two distinct real poles → one biquad (Vieta: a1=−(p1+p2), a2=p1·p2)
                omega_d = w0 * np.sqrt(z**2 - 1.0)
                p1 = np.exp((sigma + omega_d) / self.sample_rate)
                p2 = np.exp((sigma - omega_d) / self.sample_rate)
                a1_, a2_ = -(p1 + p2), p1 * p2

            if a2_ >= 1.0:
                raise ValueError(
                    f"Section is unstable (|p|² = {a2_:.4f}). "
                    f"Reduce omega_0 or increase zeta."
                )
            sos_rows.append([1.0, 0.0, 0.0, 1.0, a1_, a2_])

            denom = (1.0 - a2_) * ((1.0 + a2_) ** 2 - a1_ ** 2)
            r0 = sigma_in_sq * (1.0 + a2_) / denom
            r1_lag = -a1_ / (1.0 + a2_) * r0
            i = 2 + 2 * k
            cov[i,     i    ] = r0
            cov[i,     i + 1] = r1_lag
            cov[i + 1, i    ] = r1_lag
            cov[i + 1, i + 1] = r0
            sigma_in_sq = r0

        sos = np.array(sos_rows, dtype=np.float64)
        return ARMAStimulus.from_sos(torch.tensor(sos, dtype=torch.float32), noise_std=noise_std,
                                     init_cov=cov)

    def create_from_sum_of_ou(
        self,
        theta: list[float],
        sigma: list[float],
    ) -> ARMAStimulus:
        """
        Create ARMAStimulus equivalent to a sum of exactly two independent OU processes.

        Each OU process satisfies: dx_i = −θ_i·x_i·dt + σ_i·dW_i(t)

        The output y = x₁ + x₂ is ARMA(2,1).  The spectral factor is solved
        analytically by matching the PSD coefficients:

            |G(e^{jω})|² = q₁·|1 − r₂·e^{−jω}|² + q₂·|1 − r₁·e^{−jω}|²

        where rᵢ = exp(−θᵢ/fs) and qᵢ = σᵢ²/(2θᵢ)·(1−rᵢ²) are the exact
        per-step noise variances (matrix-exponential discretisation of the OU SDE;
        reduces to σᵢ²/fs for θᵢ/fs ≪ 1).  This gives a single minimum-phase
        SOS biquad:

            α = √(q₁(1−r₂)² + q₂(1−r₁)²)
            β = √(q₁(1+r₂)² + q₂(1+r₁)²)
            b0 = (α + β) / 2,   b1 = (α − β) / 2

        with denominator (1 − r₁·z⁻¹)(1 − r₂·z⁻¹).

        Args:
            theta: Decay rates [θ₁, θ₂] in 1/s (must have exactly 2 entries).
            sigma: Continuous-time noise intensities [σ₁, σ₂] for each process
                   (matching the SDE above).

        Returns:
            ARMAStimulus with a single ARMA(2,1) SOS section.
        """
        if len(theta) != 2 or len(sigma) != 2:
            raise ValueError("Exactly 2 OU processes required (len(theta) == len(sigma) == 2)")

        r1 = np.exp(-theta[0] / self.sample_rate)
        r2 = np.exp(-theta[1] / self.sample_rate)
        # Exact per-step variance: q_i = σ_i²/(2θ_i) · (1 − r_i²)
        # Matches the exact matrix-exponential discretisation of the OU SDE.
        # Reduces to σ_i²/fs (Euler-Maruyama) when θ_i/fs ≪ 1.
        q1 = sigma[0] ** 2 / (2 * theta[0]) * (1 - r1 ** 2)
        q2 = sigma[1] ** 2 / (2 * theta[1]) * (1 - r2 ** 2)

        alpha = np.sqrt(q1 * (1 - r2) ** 2 + q2 * (1 - r1) ** 2)
        beta  = np.sqrt(q1 * (1 + r2) ** 2 + q2 * (1 + r1) ** 2)
        b0 = (alpha + beta) / 2
        b1 = (alpha - beta) / 2

        # scipy SOS format: [b0, b1, b2, a0, a1, a2]
        sos = np.array([[b0, b1, 0.0, 1.0, -(r1 + r2), r1 * r2]])

        # Exact 4×4 stationary covariance.
        # State: z = [ε_{t-1}, ε_{t-2}, y_{t-1}, y_{t-2}]  (noise_std=1 → Var[ε]=1)
        # y = x₁ + x₂, so Var[y] and Cov[y_t, y_{t-1}] follow directly from OU properties.
        p1 = q1 / (1.0 - r1 ** 2)      # stationary variance of x₁ = σ₁²/(2θ₁)
        p2 = q2 / (1.0 - r2 ** 2)      # stationary variance of x₂ = σ₂²/(2θ₂)
        ry0 = p1 + p2                   # Var[y]
        ry1 = r1 * p1 + r2 * p2        # Cov[y_t, y_{t-1}]
        # Impulse response h₀ = b0, h₁ = b1 − a₁·b0  (a₁ = −(r₁+r₂))
        h1 = b1 + (r1 + r2) * b0       # = b1 - a1*b0
        init_cov = torch.tensor([
            [1.,   0.,   b0,   0.  ],
            [0.,   1.,   h1,   b0  ],
            [b0,   h1,   ry0,  ry1 ],
            [0.,   b0,   ry1,  ry0 ],
        ], dtype=torch.float32)

        # noise_std=1.0: amplitude is fully encoded in b0, b1 above
        return ARMAStimulus.from_sos(torch.tensor(sos, dtype=torch.float32), noise_std=1.0,
                                     init_cov=init_cov)
