import torch
import torch.nn as nn
from mamba_ssm import Mamba


class MambaTemporalEncoderLayer(nn.Module):
    """
    Mamba-based replacement for one temporal TransformerEncoderLayer.

    Input/output:
        (T, B*N, C) -> (T, B*N, C)

    Preserves the Transformer-style:
        pre-norm -> Mamba -> residual
        pre-norm -> FFN   -> residual
    """

    def __init__(
        self,
        d_model,
        dim_feedforward=2048,
        dropout=0.1,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src):
        # Pre-normalized Mamba + residual
        src2 = self.norm1(src)

        # Mamba expects (batch, sequence, dimension).
        # GroupFormer uses (T, B*N, C), so transpose temporarily.
        src2 = src2.transpose(0, 1)
        src2 = self.mamba(src2)
        src2 = src2.transpose(0, 1)

        src = src + self.dropout1(src2)

        # Pre-normalized FFN + residual
        src2 = self.norm2(src)
        src2 = self.linear2(
            self.dropout(
                self.activation(
                    self.linear1(src2)
                )
            )
        )

        src = src + self.dropout2(src2)

        return src


class MambaTemporalEncoder(nn.Module):
    """
    Stack of Mamba temporal encoder layers.

    Input/output:
        (T, B*N, C) -> (T, B*N, C)
    """

    def __init__(
        self,
        d_model,
        num_layers=1,
        dim_feedforward=2048,
        dropout=0.1,
        norm=None,
        d_state=16,
        d_conv=4,
        expand=2,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            MambaTemporalEncoderLayer(
                d_model=d_model,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            for _ in range(num_layers)
        ])

        self.norm = norm

    def forward(self, src):
        output = src

        for layer in self.layers:
            output = layer(output)

        if self.norm is not None:
            output = self.norm(output)

        return output
