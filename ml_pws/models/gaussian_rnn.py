import torch
import torch.nn as nn

import lightning as L

"""
Gaussian RNNs for estimating mutual information via density estimation. The idea is to learn a Gaussian
For what? classic Density_of_Events (DoE) estimator idea: train a conditional model and a marginal model,
then subtract their log probabilities to estimate MI per time point or per trajectory.

"""


class GaussianRNN(nn.Module):
    """ RNN that models p(x_t | x_{<t}) as a Gaussian distribution with mean and variance output by the RNN."""
    def __init__(self, features: int, hidden_size: int, num_layers: int = 1):
        super(GaussianRNN, self).__init__()
        self.hidden_dim = hidden_size
        self.num_layers = num_layers

        # RNN layer
        self.rnn = nn.RNN(features, hidden_size, num_layers, batch_first=True)

        # Linear layer to output mean and log-variance
        self.output_layer = nn.Linear(hidden_size, 2)  # 2 for mean and log-variance

    def forward(self, x: torch.Tensor):
        batch_size, seq_len = x.size()

        # shift right
        x = x.roll(1, 1).unsqueeze(-1)  # (batch_size, seq_len, 1)
        x[:, 0, :] = 0.0

        # Forward through RNN
        rnn_out, hidden = self.rnn(x)

        # Output mean and log-variance
        output = self.output_layer(rnn_out)  # (batch_size, seq_len, 2)
        mean, log_var = torch.split(output, 1, -1)  # (batch_size, seq_len, 1)

        return mean.squeeze(-1), log_var.squeeze(-1)

    def log_p(self, x: torch.Tensor):
        mean, log_var = self(x)
        var = torch.exp(log_var)
        log_prob = -0.5 * (torch.log(2 * torch.pi * var) + (x - mean) ** 2 / var)
        return log_prob


class ConditionalGaussianRNN(GaussianRNN):
    """ RNN that models p(x_t | s_t, x_{<t}) as a Gaussian distribution with mean and variance output by the RNN."""
    def __init__(
        self,
        input_features: int,
        output_features: int,
        hidden_size: int,
        num_layers: int = 1,
    ):
        super().__init__(input_features + output_features, hidden_size, num_layers)
        self.input_features = input_features
        self.output_features = output_features

    def forward(self, s: torch.Tensor, x: torch.Tensor):
        s = s.unsqueeze(-1)

        # shift right
        x = x.roll(1, 1).unsqueeze(-1)  # (batch_size, seq_len, 1)
        x[:, 0, :] = 0.0

        input_data = torch.cat([s, x], dim=2)

        # Forward through RNN
        rnn_out, hidden = self.rnn(input_data)

        # Output mean and log-variance
        output = self.output_layer(rnn_out)  # (batch_size, seq_len, 2)
        mean, log_var = torch.split(output, 1, -1)  # (batch_size, seq_len, 1)

        return mean.squeeze(-1), log_var.squeeze(-1)

    def log_p(self, s: torch.Tensor, x: torch.Tensor):
        # computes the conditional log‑likelihood under the predicted Gaussian.
        mean, log_var = self(s, x)
        var = torch.exp(log_var)
        log_prob = -0.5 * (torch.log(2 * torch.pi * var) + (x - mean) ** 2 / var)
        return log_prob


class DoeEstimator(L.LightningModule):
    """Train both models and provide an MI estimate.
    Baseline model implementations. """
    def __init__(self, input_dim, hidden_dim, num_layers=1, learning_rate=1e-3):
        super().__init__()
        self.lr = learning_rate
        self.conditional_model = ConditionalGaussianRNN(
            input_dim, input_dim, hidden_dim, num_layers
        )
        self.marginal_model = GaussianRNN(input_dim, hidden_dim, num_layers)
        self.save_hyperparameters()

    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        s, x = batch
        criterion = nn.GaussianNLLLoss()

        # conditional model
        mean, log_var = self.conditional_model(s, x)
        cond_loss = criterion(mean, x, log_var.exp())
        self.log("cond_loss", cond_loss)

        # marginal model
        mean, log_var = self.marginal_model(x)
        marg_loss = criterion(mean, x, log_var.exp())
        self.log("marg_loss", marg_loss)

        loss = cond_loss + marg_loss

        self.log(
            "train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True
        )

        return loss

    def validation_step(self, batch, batch_index):
        # training_step defines the train loop.
        s, x = batch
        criterion = nn.GaussianNLLLoss()

        # conditional model
        mean, log_var = self.conditional_model(s, x)
        cond_loss = criterion(mean, x, log_var.exp())

        # marginal model
        mean, log_var = self.marginal_model(x)
        marg_loss = criterion(mean, x, log_var.exp())

        self.log("val_loss", cond_loss + marg_loss)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer

    def estimate_mutual_information(self, s, x):
        self.eval()
        with torch.no_grad():
            mi = self.conditional_model.log_p(s, x) - self.marginal_model.log_p(x)

        return mi
# Cnclusion: GaussianRNN models the marginal distribution - ConditionalGaussianRNN extends GaussianRNN (via inheritance) to model the conditional distribution.
"""
1) DoE (Benchmark): computes MI by directly subtracting log-likelihoods at each time point. 
It's fast but can be biased if the Gaussian assumption doesn't fit the data well.

2) ML-PWS (paper's method): learns a generative model (could also be an RNN), 
then uses PWS to compute the information rate by importance sampling over trajectory space. This is exact (in principle) but requires extra machinery.
"""