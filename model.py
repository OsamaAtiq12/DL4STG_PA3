"""Lightweight spatio-temporal forecaster for LargeST-SD.

The temporal encoder is shared by every model. The spatial step is a
single graph convolution with a skip connection, H = ReLU(A_hat Z W) + Z. The temporal-only model
skips that step and sends Z straight to the same forecasting head.
"""

import torch
import torch.nn as nn

from config import EMBED_DIM, HIDDEN, HISTORY, HORIZON, KERNEL


class TemporalEncoder(nn.Module):
    def __init__(self, hidden=HIDDEN, steps=HISTORY, kernel=KERNEL):
        super().__init__()
        padding = (0, kernel // 2)
        self.conv1 = nn.Conv2d(1, hidden, kernel_size=(1, kernel), padding=padding)
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=(1, kernel), padding=padding)
        self.proj = nn.Linear(steps * hidden, hidden)

    def forward(self, x):
        # x: (B, T, N) -> (B, 1, N, T)
        h = x.permute(0, 2, 1).unsqueeze(1)
        h = torch.relu(self.conv1(h))
        h = torch.relu(self.conv2(h))
        b, d, n, t = h.shape
        h = h.permute(0, 2, 1, 3).reshape(b, n, d * t)
        return self.proj(h)


class ForecastHead(nn.Module):
    def __init__(self, hidden=HIDDEN, horizon=HORIZON):
        super().__init__()
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, h):
        # (B, N, d) -> (B, horizon, N)
        return self.fc(h).permute(0, 2, 1)


class STForecaster(nn.Module):
    def __init__(
        self,
        n_nodes,
        graph,
        alpha=0.5,
        hidden=HIDDEN,
        embed_dim=EMBED_DIM,
    ):
        super().__init__()
        if graph not in {"none", "fixed", "adaptive", "hybrid"}:
            raise ValueError(graph)
        self.graph = graph
        self.alpha = float(alpha)
        self.temporal = TemporalEncoder(hidden=hidden)
        self.head = ForecastHead(hidden=hidden)
        self.spatial = None
        if graph != "none":
            self.spatial = nn.Linear(hidden, hidden, bias=False)
        if graph in {"fixed", "hybrid"}:
            self.register_buffer("A_fixed", torch.zeros(n_nodes, n_nodes))
        if graph in {"adaptive", "hybrid"}:
            self.E1 = nn.Parameter(torch.empty(n_nodes, embed_dim))
            self.E2 = nn.Parameter(torch.empty(n_nodes, embed_dim))
            nn.init.xavier_uniform_(self.E1)
            nn.init.xavier_uniform_(self.E2)

    def adaptive_adjacency(self):
        scores = torch.relu(self.E1 @ self.E2.transpose(0, 1))
        return torch.softmax(scores, dim=-1)

    def adjacency(self):
        if self.graph == "fixed":
            return self.A_fixed
        if self.graph == "adaptive":
            return self.adaptive_adjacency()
        if self.graph == "hybrid":
            learned = self.adaptive_adjacency()
            return self.alpha * self.A_fixed + (1.0 - self.alpha) * learned
        return None

    def forward(self, x):
        z = self.temporal(x)
        if self.spatial is None:
            h = z
        else:
            support = torch.matmul(self.adjacency(), z)
            # Residual connection: keeps the sensor's own temporal features
            # so a row-normalised A_hat (self weight ~1/25) cannot wash them out.
            h = torch.relu(self.spatial(support)) + z
        return self.head(h)
