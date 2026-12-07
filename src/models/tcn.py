"""Temporal Convolutional Network for pose-based stroke classification."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MaskedBatchNorm1d(nn.Module):
    """Batch normalization whose statistics use only valid (mask=1) positions."""

    def __init__(self, channels: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean", torch.zeros(channels))
        self.register_buffer("running_var", torch.ones(channels))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        if self.training:
            count = mask.sum().clamp_min(1.0)
            mean = (x * mask).sum(dim=(0, 2)) / count
            var = (((x - mean[None, :, None]) ** 2) * mask).sum(dim=(0, 2)) / count
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var)
        else:
            mean, var = self.running_mean, self.running_var
        normalized = (x - mean[None, :, None]) / torch.sqrt(var[None, :, None] + self.eps)
        return normalized * self.weight[None, :, None] + self.bias[None, :, None]


class TemporalBlock(nn.Module):
    """Residual temporal block with dilated 1D convolutions; padded positions stay zero."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.norm1 = MaskedBatchNorm1d(channels)
        self.norm2 = MaskedBatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        residual = x
        out = self.relu(self.norm1(self.conv1(x), mask)) * mask
        out = self.dropout(out)
        out = self.relu(self.norm2(self.conv2(out), mask)) * mask
        out = self.dropout(out)
        return residual + out


class TCNEncoder(nn.Module):
    """A compact dilated TCN encoder; features at padded frames are zeroed after every block."""

    def __init__(
        self,
        input_channels: int = 10,
        channels: int = 32,
        num_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_channels, channels, kernel_size=1)
        self.blocks = nn.ModuleList()
        for level in range(num_blocks):
            dilation = 2 ** level
            self.blocks.append(
                TemporalBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected input of shape (batch, channels, time); got {tuple(x.shape)}")
        x = self.input_projection(x) * mask
        for block in self.blocks:
            x = block(x, mask)
        return x


class StrokeClassifierTCN(nn.Module):
    """Temporal classifier with masked mean pooling; the last input channel is the validity mask."""

    def __init__(
        self,
        n_classes: int,
        input_channels: int = 10,
        channels: int = 32,
        num_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_channels < 2:
            raise ValueError("input_channels must include at least one angle channel and the validity mask")
        self.input_channels = int(input_channels)
        self.encoder = TCNEncoder(
            input_channels=input_channels,
            channels=channels,
            num_blocks=num_blocks,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.classifier = nn.Linear(channels, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 3:
            raise ValueError(f"Expected input of shape (batch, channels, time); got {tuple(x.shape)}")
        if x.shape[1] != self.input_channels:
            raise ValueError(f"Expected {self.input_channels} input channels, got {x.shape[1]}")
        mask = x[:, -1:, :]
        features = self.encoder(x * mask, mask)
        pooled = (features * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
        return self.classifier(pooled)


class _BaselineBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        out = self.dropout(self.relu(self.norm1(self.conv1(x))))
        out = self.dropout(self.relu(self.norm2(self.conv2(out))))
        return x + out


class _BaselineEncoder(nn.Module):
    def __init__(self, input_channels: int, channels: int, num_blocks: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_channels, channels, kernel_size=1)
        self.blocks = nn.ModuleList(_BaselineBlock(channels, kernel_size, 2**i, dropout) for i in range(num_blocks))

    def forward(self, x: Tensor) -> Tensor:
        x = self.input_projection(x)
        for block in self.blocks:
            x = block(x)
        return x


class BaselineTCN(nn.Module):
    """Main TCN of results/run_1080p60: 9 angle channels, plain BatchNorm, pooling incl. padding.

    Rebuilt from the checkpoints for inference; reproduces all stored confusion matrices.
    Input must not contain the validity channel appended by the current loader.
    """

    def __init__(
        self,
        n_classes: int,
        input_channels: int = 9,
        channels: int = 32,
        num_blocks: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = _BaselineEncoder(input_channels, channels, num_blocks, kernel_size, dropout)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(channels, n_classes))

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.encoder(x))


def build_tcn(n_classes: int, model_config: dict, default_input_channels: int | None = None) -> nn.Module:
    """Build the TCN named by ``model_config['variant']``: ``baseline`` (main run) or masked (default)."""
    kwargs = dict(
        n_classes=n_classes,
        input_channels=int(model_config.get("input_channels", default_input_channels)),
        channels=int(model_config["channels"]),
        num_blocks=int(model_config["num_blocks"]),
        kernel_size=int(model_config["kernel_size"]),
        dropout=float(model_config["dropout"]),
    )
    legacy = "variant" not in model_config and int(model_config.get("input_channels", default_input_channels)) == 9
    if model_config.get("variant", "baseline" if legacy else "masked") == "baseline":
        return BaselineTCN(**kwargs)
    return StrokeClassifierTCN(**kwargs)
