import torch
import torch.nn as nn
import math


class EchoStateNetwork(nn.Module):
    def __init__(
        self,
        reservoir_size: int = 200,
        spectral_radius: float = 0.9,
        input_scale: float = 1.0,
        feedback_scale: float = 0.0,
        noise_scale: float = 1.0,
        relaxation_rate: float = 1.0,
        sparsity: float = 0.01,
        seed: int = 42,
    ):
        super().__init__()
        gen = torch.Generator()
        gen.manual_seed(seed)

        self.rnn = nn.RNNCell(input_size=2, hidden_size=reservoir_size, bias=False)

        self.readout = nn.Linear(reservoir_size, 1, bias=False)

        with torch.no_grad():
            # Reservoir weights
            W = self.rnn.weight_hh
            nn.init.normal_(W, generator=gen)
            mask = torch.rand(reservoir_size, reservoir_size, generator=gen) < sparsity
            W.mul_(mask)
            eigvals = torch.linalg.eigvals(W)
            sr = eigvals.abs().max()
            W.mul_(spectral_radius / sr)
            nn.init.normal_(
                self.rnn.weight_ih,
                generator=gen,
            )
            self.rnn.weight_ih.mul_(torch.tensor([input_scale, feedback_scale]))
            nn.init.normal_(
                self.readout.weight, std=1 / math.sqrt(reservoir_size), generator=gen
            )

        self.noise_scale = nn.Parameter(
            torch.tensor(noise_scale, dtype=torch.float32), requires_grad=False
        )
        self.relaxation_rate = nn.Parameter(
            torch.tensor(relaxation_rate, dtype=torch.float32), requires_grad=False
        )

    def step(
        self,
        s_t: torch.Tensor,
        x_t: torch.Tensor,
        x_prev: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step reservoir update and log-likelihood.

        Args:
            s_t:    (N,) stimulus at time t
            x_t:    (N,) observation at time t
            x_prev: (N,) observation at time t-1
            h:      (N, hidden_size) reservoir state

        Returns:
            h_new: (N, hidden_size) updated reservoir state
            lp:    (N,) log p(x_t | s_t, x_{t-1})
        """
        rnn_in = torch.stack((s_t, x_prev), dim=-1)
        h_new = self.rnn(rnn_in, h)
        params = self.readout(h_new)
        mu = params[:, 0] + torch.exp(-self.relaxation_rate) * x_prev
        sigma = self.noise_scale
        lp = (
            -0.5 * ((x_t - mu) / sigma) ** 2
            - torch.log(sigma)
            - 0.5 * math.log(2 * math.pi)
        )
        return h_new, lp

    def log_prob(self, x: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """
        Compute log p(x | s) for a batch of trajectories.

        Args:
            x: shape (batch_size, T)
            s: shape (batch_size, T), the noise used during sampling.
            If None, defaults to zeros (i.e. conditions on s=0).

        Returns:
            log_prob: shape (batch_size,)
        """
        batch_size, T = x.shape

        if s is None:
            s = torch.zeros(batch_size, T, device=x.device)

        h = torch.zeros(batch_size, self.rnn.hidden_size, device=x.device)
        x_prev = torch.zeros(batch_size, device=x.device)
        log_prob = torch.zeros(batch_size, device=x.device)

        for t in range(T):
            h, lp = self.step(s[:, t], x[:, t], x_prev, h)
            log_prob += lp
            x_prev = x[:, t]

        return log_prob

    @torch.no_grad()
    def sample(self, s: torch.Tensor):
        batch_size, dim, T = s.shape
        if dim != 1:
            raise ValueError("input must be 1D")
        h = torch.zeros(batch_size, self.rnn.hidden_size)

        x = torch.zeros((batch_size, T + 1))
        for t in range(T):
            rnn_in = torch.stack([s[:, 0, t], x[:, t]], dim=-1)
            h = self.rnn(rnn_in, h)
            params = self.readout(h)
            mu = params[:, 0] + torch.exp(-self.relaxation_rate) * x[:, t]
            sigma = self.noise_scale
            x[:, t + 1] = torch.randn(batch_size) * sigma + mu

        return x[:, 1:].unsqueeze(1)


class ConditionalLSTM(nn.Module):
    """LSTM-based autoregressive model with the same interface as EchoStateNetwork.

    Inputs: external stimulus s and previous observation x_prev.
    Outputs: Gaussian distribution over x_t parameterised by (mu, sigma).
    Hidden state h is a tuple (h_t, c_t) as returned by nn.LSTMCell.
    """

    def __init__(self, hidden_size: int = 200, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTMCell(input_size=2, hidden_size=hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(hidden_size, 2)

    def _init_state(self, batch_size: int, device: torch.device):
        z = torch.zeros(batch_size, self.lstm.hidden_size, device=device)
        return (z, z.clone())

    def step(
        self,
        s_t: torch.Tensor,
        x_t: torch.Tensor,
        x_prev: torch.Tensor,
        h: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Single-step LSTM update and log-likelihood.

        Args:
            s_t:    (N,) stimulus at time t
            x_t:    (N,) observation at time t
            x_prev: (N,) observation at time t-1
            h:      tuple of (h_t, c_t), each (N, hidden_size)

        Returns:
            h_new: updated (h_t, c_t) tuple
            lp:    (N,) log p(x_t | s_t, x_{t-1})
        """
        rnn_in = torch.stack([s_t, x_prev], dim=-1)
        h_new = self.lstm(rnn_in, h)
        params = self.readout(self.dropout(h_new[0]))
        mu, log_sigma = params[:, 0], params[:, 1]
        sigma = torch.sigmoid(log_sigma)
        lp = (
            -0.5 * ((x_t - mu) / sigma) ** 2
            - torch.log(sigma)
            - 0.5 * math.log(2 * math.pi)
        )
        return h_new, lp

    def log_prob(self, x: torch.Tensor, s: torch.Tensor | None = None) -> torch.Tensor:
        """Compute log p(x | s) for a batch of trajectories.

        Args:
            x: (batch_size, T)
            s: (batch_size, T); defaults to zeros when None.

        Returns:
            log_prob: (batch_size,)
        """
        batch_size, T = x.shape
        if s is None:
            s = torch.zeros(batch_size, T, device=x.device)

        h = self._init_state(batch_size, x.device)
        x_prev = torch.zeros(batch_size, device=x.device)
        log_prob = torch.zeros(batch_size, device=x.device)

        for t in range(T):
            h, lp = self.step(s[:, t], x[:, t], x_prev, h)
            log_prob += lp
            x_prev = x[:, t]

        return log_prob

    @torch.no_grad()
    def sample(self, s: torch.Tensor) -> torch.Tensor:
        """Autoregressively sample x given stimulus s.

        Args:
            s: (batch_size, T)

        Returns:
            x: (batch_size, T)
        """
        batch_size, T = s.shape
        h = self._init_state(batch_size, s.device)

        x = [torch.zeros(batch_size, device=s.device)]
        for t in range(T):
            rnn_in = torch.stack([s[:, t], x[t]], dim=-1)
            h = self.lstm(rnn_in, h)
            params = self.readout(h[0])
            mu, log_sigma = params[:, 0], params[:, 1]
            x_t = (
                torch.randn(batch_size, device=s.device) * torch.sigmoid(log_sigma) + mu
            )
            x.append(x_t)

        return torch.stack(x[1:], dim=-1)


def fit_conditional_lstm(
    model: ConditionalLSTM,
    s: torch.Tensor,
    x: torch.Tensor,
    n_epochs: int = 500,
    lr: float = 1e-3,
    batch_size: int | None = None,
) -> list[float]:
    """Train a ConditionalLSTM by minimising negative log-likelihood.

    Args:
        model:      the ConditionalLSTM to train (modified in-place).
        s:          (N, T) stimulus data.
        x:          (N, T) observation data.
        n_epochs:   number of gradient steps.
        lr:         Adam learning rate.
        batch_size: mini-batch size; uses the full dataset when None.

    Returns:
        losses: NLL per epoch (length n_epochs).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    N = x.shape[0]
    losses = []

    model.train()
    for _ in range(n_epochs):
        if batch_size is None or batch_size >= N:
            epoch_loss = -model.log_prob(x, s).mean()
            optimizer.zero_grad()
            epoch_loss.backward()
            optimizer.step()
            losses.append(epoch_loss.item())
        else:
            perm = torch.randperm(N, device=x.device)
            epoch_loss_sum = 0.0
            n_batches = 0
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                loss = -model.log_prob(x[idx], s[idx]).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss_sum += loss.item()
                n_batches += 1
            losses.append(epoch_loss_sum / n_batches)

    model.eval()
    return losses
