"""
logit_alignment.py
    - Scaled Logit Alignment (SLA) for quantization-aware training

Based on
    - D.-W. Kim and S.-H. Bae, "Improving data-free quantization with
      confidence-guided data synthesis", ICT Express 12 (2026), Eq. (9)-(10)
"""
import torch
from torch import nn


class ScaledLogitAlignment(nn.Module):
    """
    Align the raw logits of the full-precision and quantized models in the output
    space of a shared adapter followed by scaled dot-product attention.

    The paper does not state what the attention tokens are. Each class logit is one
    token here, the layout consistent with the GFLOPs reported in its Table 7.
    Args:
        dim: embedding and attention dimension d
    """
    def __init__(self, dim=512):
        super().__init__()
        self.adapter = nn.Sequential(nn.Linear(1, dim), nn.LayerNorm(dim), nn.ReLU())
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim ** -0.5

    def attend(self, logits):
        """
        Compute the attention-enhanced representation of raw logits
        Args:
            logits: raw logits of shape (batch, classes)
        Returns:
            representation of shape (batch, classes, dim)
        """
        tokens = self.adapter(logits.unsqueeze(-1))
        scores = self.query(tokens) @ self.key(tokens).transpose(-2, -1) * self.scale
        return torch.softmax(scores, dim=-1) @ self.value(tokens)

    def forward(self, student_logits, teacher_logits):
        """
        Compute the unweighted alignment loss, the squared L2 norm of Eq. (10)
        averaged over the batch; the teacher receives no gradient
        Args:
            student_logits: raw logits of the quantized model
            teacher_logits: raw logits of the full-precision model
        """
        diff = self.attend(student_logits) - self.attend(teacher_logits.detach())
        return diff.pow(2).sum(dim=(1, 2)).mean()
