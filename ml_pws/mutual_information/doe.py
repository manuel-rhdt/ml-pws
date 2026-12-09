import torch

import lightning as L

from ..models.gaussian_rnn import GaussianRNN, ConditionalGaussianRNN


class DoeEstimator(L.LightningModule):
    """Mutual information estimator based on the Difference of Entropies (DoE).

    Fits a conditional model p(x|s) and a marginal model p(x) using Gaussian
    RNNs, then estimates I(S; X) as E[log p(x|s) - log p(x)].

    Args:
        input_dim:     dimensionality of the stimulus s.
        output_dim:    dimensionality of the observation x.
        hidden_dim:    RNN hidden state size.
        num_layers:    number of stacked RNN layers.
        learning_rate: Adam learning rate.
        rank:          rank of the low-rank covariance factor (0 = diagonal).
        grad_clip:     maximum gradient norm, applied to each network separately
                       so that a spike in one does not shrink the other's update.
                       None disables clipping.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        learning_rate: float = 1e-3,
        dropout: float = 0.05,
        rank: int = 0,
        grad_clip: float | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.grad_clip = grad_clip
        self.conditional_model = ConditionalGaussianRNN(
            input_dim, output_dim, hidden_dim, num_layers, dropout=dropout, rank=rank
        )
        self.marginal_model = GaussianRNN(
            output_dim, hidden_dim, num_layers, dropout=dropout, rank=rank
        )

    def _forward(self, s: torch.Tensor, x: torch.Tensor):
        """Run both models; return (dist_c, dist_m)."""
        return self.conditional_model(s, x), self.marginal_model(x)

    def _loss(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        dist_c, dist_m = self._forward(s, x)
        return -(dist_c.log_prob(x) + dist_m.log_prob(x)).mean()

    def training_step(self, batch, batch_idx):
        s, x = batch
        loss = self._loss(s, x)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        s, x = batch
        dist_c, dist_m = self._forward(s, x)
        lp_c = dist_c.log_prob(x)
        lp_m = dist_m.log_prob(x)
        loss = -(lp_c + lp_m).mean()
        mi = (lp_c - lp_m).sum(dim=-1).mean()
        self.log("val_loss", loss, prog_bar=True)
        # The two networks share no weights, so each can be selected on its own loss
        self.log("val_loss_cond", -lp_c.mean())
        self.log("val_loss_marg", -lp_m.mean())
        self.log("val_mi", mi, prog_bar=True)

    def on_before_optimizer_step(self, optimizer):
        if self.grad_clip is None:
            return
        for name, net in (("cond", self.conditional_model), ("marg", self.marginal_model)):
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), self.grad_clip)
            if self._trainer is not None:
                self.log(f"grad_norm_{name}", norm)  # norm before clipping

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

    def pointwise_mi(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Per-timestep pointwise MI estimate: log p(x_t|s, x_{<t}) - log p(x_t|x_{<t}).

        Args:
            s: (N, seq_len, s_dim) stimulus tensor.
            x: (N, seq_len, x_dim) observation tensor.

        Returns:
            (N, seq_len) tensor of per-timestep log-likelihood ratios.
            Applying cumsum along dim=-1 gives MI as a function of sequence length.
        """
        return self.conditional_model.log_probability(
            s, x
        ) - self.marginal_model.log_probability(x)

    @torch.no_grad()
    def mutual_information(self, s: torch.Tensor, x: torch.Tensor) -> float:
        """Estimate I(S; X) as E[log p(x|s) - log p(x)].

        Sums the pointwise MI over the sequence dimension and averages over
        the batch, returning the total mutual information per trial in nats.

        Args:
            s: (N, seq_len, s_dim) stimulus tensor.
            x: (N, seq_len, x_dim) observation tensor.

        Returns:
            Estimated mutual information in nats.
        """
        self.eval()
        return self.pointwise_mi(s, x).sum(dim=-1).mean().item()
