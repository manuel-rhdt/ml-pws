"""
Linear state-space model (SSM) stimulus, compatible with the StimulusModel protocol.

LinearSSMStimulus: generates a 1D output from n-dimensional white noise via

    x_t = A·x_{t-1} + B·u_t,   u_t ~ N(0, I_n)
    y_t = C·x_t
"""

import numpy as np
import torch
import torch.nn as nn
from scipy import signal
from typing import Tuple


class LinearSSMStimulus(nn.Module):
    """
    Stimulus model based on a linear state-space model (SSM).

    Generates a 1D stimulus from n-dimensional white noise:

        x_t = A·x_{t-1} + B·u_t,   u_t ~ N(0, I_n)
        y_t = C·x_t

    where x ∈ R^m is the hidden state, u ∈ R^n is multi-dimensional white
    noise, and y ∈ R is the scalar output.

    The state stored between time steps is x_{t-1}, shape ``(n_batch, state_dim)``.

    ``evaluate()`` advances the state with a Kalman (MMSE linear) update given
    the observed output.  For ``noise_dim = 1`` this recovers the true x_t
    exactly; for ``noise_dim > 1`` it is the minimum-variance linear estimate
    (marginalizing over the unobservable noise directions).

    Args:
        A: State transition matrix, shape ``(state_dim, state_dim)``.
        B: Input (noise) matrix, shape ``(state_dim, noise_dim)``.
        C: Output vector, shape ``(state_dim,)``.
    """

    def __init__(self, A, B, C):
        super().__init__()

        A = torch.as_tensor(A, dtype=torch.float32)
        B = torch.as_tensor(B, dtype=torch.float32)
        C = torch.as_tensor(C, dtype=torch.float32).flatten()
        m = A.shape[0]
        if A.shape != (m, m):
            raise ValueError(f"A must be square, got {A.shape}")
        if B.shape[0] != m:
            raise ValueError(f"B must have {m} rows, got {B.shape}")
        if C.shape != (m,):
            raise ValueError(f"C must have shape ({m},), got {C.shape}")

        self.A = nn.Parameter(A, requires_grad=False)
        self.B = nn.Parameter(B, requires_grad=False)
        self.C = nn.Parameter(C, requires_grad=False)

        # Per-step output noise variance: V_noise = ||C·B||²  (scalar)
        CB = C @ B          # (noise_dim,)
        V_noise = float((CB * CB).sum())

        # Kalman gain: K = B·B^T·C^T / V_noise  (state_dim,)
        # State update in evaluate(): x_t = A·x_{t-1} + K·residual
        K = (B @ CB) / V_noise  # (m,)

        # Predicted-mean coefficient: pred_mean = x @ _CA,  _CA = A^T·C
        CA = A.T @ C    # (m,)

        self.register_buffer('_CA', CA)
        self.register_buffer('_K', K)
        self.register_buffer('_V_noise', torch.tensor(V_noise))

    @property
    def state_dim(self) -> int:
        return self.A.shape[0]

    @property
    def noise_dim(self) -> int:
        return self.B.shape[1]

    def initial_state(self, n: int, device=None) -> torch.Tensor:
        """Zero initial state, shape ``(n, state_dim)``."""
        return torch.zeros(n, self.state_dim, device=device, dtype=torch.float32)

    def propagate(self, state: torch.Tensor, n_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate n_steps of stimulus from the SSM.

        Args:
            state: Hidden state x_{t-1}, shape ``(n_batch, state_dim)``.
            n_steps: Number of time steps.

        Returns:
            stimulus: ``(n_batch, 1, n_steps)``.
            new_state: Updated state ``(n_batch, state_dim)`` after last step.
        """
        x = state
        device = x.device
        stimulus_list = []
        for _ in range(n_steps):
            u = torch.randn(x.shape[0], self.noise_dim, device=device)
            x = x @ self.A.T + u @ self.B.T    # (n_batch, m)
            stimulus_list.append(x @ self.C)    # (n_batch,)
        stimulus = torch.stack(stimulus_list, dim=1).unsqueeze(1)  # (n_batch, 1, n_steps)
        return stimulus, x

    def evaluate(self, state: torch.Tensor, stimulus: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute log p(stimulus | state) and advance state via Kalman update.

        The marginal distribution of y_t given x_{t-1}:

            y_t | x_{t-1}  ~  N(C·A·x_{t-1},  V_noise)

        where V_noise = ||C·B||² is the per-step output noise variance.

        The state is advanced with the minimum-variance linear (Kalman) update:

            x_t = A·x_{t-1} + K · (y_t − C·A·x_{t-1})

        where K = B·B^T·C^T / V_noise.  For ``noise_dim = 1`` this recovers
        the true x_t exactly; for ``noise_dim > 1`` it uses only the component
        of u_t observable from y_t, discarding the null-space directions.

        Args:
            state:    Hidden state x_{t-1}, shape ``(n_batch, state_dim)``.
            stimulus: ``(n_batch, 1, n_steps)``.

        Returns:
            log_probs: ``(n_batch, n_steps)`` — per-step log p(y_t | x_{t-1}).
            new_state: Updated state ``(n_batch, state_dim)`` after last step.
        """
        stimulus = stimulus[:, 0, :] if stimulus.ndim == 3 else stimulus
        n_steps = stimulus.shape[1]
        sigma = self._V_noise.sqrt()

        x = state
        log_probs_list = []
        for t in range(n_steps):
            y_t = stimulus[:, t]                                # (n_batch,)
            mu = x @ self._CA                                   # (n_batch,)
            log_probs_list.append(torch.distributions.Normal(mu, sigma).log_prob(y_t))

            residual = y_t - mu                                 # (n_batch,)
            x = x @ self.A.T + residual.unsqueeze(1) * self._K # Kalman update

        return torch.stack(log_probs_list, dim=1), x

    def poles(self) -> torch.Tensor:
        """Eigenvalues of A. Returns complex tensor of shape ``(state_dim,)``."""
        return torch.linalg.eigvals(self.A)


class SSMInitializer:
    """
    Build :class:`LinearSSMStimulus` models from frequency/damping specifications.

    Uses the same pole-placement approach as ``ARInitializer``, but constructs
    a full state-space model with explicit A, B, C matrices so that zeros can
    be added independently of poles.

    Args:
        sample_rate: Sampling rate in Hz (default: 100 Hz).
    """

    def __init__(self, sample_rate: float = 100.0):
        self.sample_rate = sample_rate

    def from_poles(
        self,
        poles: list,
    ) -> LinearSSMStimulus:
        """
        Build an SSM from a list of (possibly complex) discrete-time poles.

        Conjugate pairs are handled automatically — supply only one pole from
        each pair (the one with positive imaginary part) and the method adds
        its conjugate.  Real poles should be supplied as real scalars.

        The state-space realization is companion-form (via ``scipy.signal.zpk2ss``
        with no zeros), and the output vector C is set to ``[1, 0, ..., 0]``.

        Args:
            poles: List of discrete-time poles. Complex poles should satisfy
                   ``|p| < 1`` for stability. Supply one of each conjugate pair.

        Returns:
            LinearSSMStimulus: Configured model.
        """
        full_poles = []
        for p in poles:
            p = complex(p)
            full_poles.append(p)
            if abs(p.imag) > 1e-10:
                full_poles.append(p.conjugate())

        poles_arr = np.array(full_poles, dtype=np.complex128)
        if np.any(np.abs(poles_arr) >= 1.0):
            bad = np.abs(poles_arr[np.abs(poles_arr) >= 1.0])
            raise ValueError(f"Unstable poles detected: |z| = {bad}")

        A, B, C, _ = signal.zpk2ss([], poles_arr, 1.0)
        return LinearSSMStimulus(
            A.real.astype(np.float32),
            B.real.astype(np.float32),
            C[0].real.astype(np.float32),
        )

    def from_harmonic_oscillators(
        self,
        omega_0: list,
        zeta: list,
    ) -> LinearSSMStimulus:
        """
        Build an SSM as a cascade of damped harmonic oscillators.

        Each oscillator contributes a conjugate pole pair placed via the
        matched-pole method (z = exp(s·T)), identical to
        ``ARInitializer.create_from_harmonic_oscillators``.

        Args:
            omega_0: Undamped natural frequency of each oscillator in rad/s.
            zeta: Damping ratio for each oscillator (must be > 0).

        Returns:
            LinearSSMStimulus: Configured model.
        """
        if len(omega_0) != len(zeta):
            raise ValueError(
                f"omega_0 and zeta must have the same length, "
                f"got {len(omega_0)} and {len(zeta)}"
            )

        poles = []
        for w0, z in zip(omega_0, zeta):
            if w0 <= 0:
                raise ValueError(f"omega_0 must be positive, got {w0}")
            if z <= 0:
                raise ValueError(f"zeta must be positive, got {z}")
            sigma = -z * w0
            if z < 1.0:
                omega_d = w0 * np.sqrt(1.0 - z**2)
                p = np.exp((sigma + 1j * omega_d) / self.sample_rate)
                poles.extend([p, np.conj(p)])
            elif z == 1.0:
                p = np.exp(sigma / self.sample_rate)
                poles.extend([p, p])
            else:
                omega_d = w0 * np.sqrt(z**2 - 1.0)
                poles.extend([
                    np.exp((sigma + omega_d) / self.sample_rate),
                    np.exp((sigma - omega_d) / self.sample_rate),
                ])

        poles_arr = np.array(poles, dtype=np.complex128)
        if np.any(np.abs(poles_arr) >= 1.0):
            bad = np.abs(poles_arr[np.abs(poles_arr) >= 1.0])
            raise ValueError(
                f"Some poles are outside the unit circle (unstable): |z| = {bad}. "
                f"Reduce omega_0 or increase zeta."
            )

        A, B, C, _ = signal.zpk2ss([], poles_arr, 1.0)
        return LinearSSMStimulus(
            A.real.astype(np.float32),
            B.real.astype(np.float32),
            C[0].real.astype(np.float32),
        )
