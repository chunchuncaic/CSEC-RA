import torch
from torch import nn


class ObjectMemoryUpdater(nn.Module):
    """
    只更新已经完成身份匹配的实体描述。

    输入：
        historical: [N, D] 历史实体描述
        current:    [N, D] 当前实体描述
        confidence: [N, 1] 当前观测可靠性，范围[0,1]

    输出：
        updated:    [N, D] 更新后的描述
        gate:       [N, D] 实际更新门

    不负责：
        身份匹配、新ID分配、缺失管理。
    """

    def __init__(self, feature_dim=512, hidden_dim=256):
        super().__init__()
        self.feature_dim = feature_dim

        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
        )

    def forward(self, historical, current, confidence):
        if historical.ndim != 2:
            raise ValueError("historical必须是[N,D]")
        if historical.shape != current.shape:
            raise ValueError("历史与当前描述的形状必须一致")
        if historical.shape[1] != self.feature_dim:
            raise ValueError("实体描述维度与模块配置不一致")
        if confidence.shape != (historical.shape[0], 1):
            raise ValueError("confidence必须是[N,1]")

        tensors = (historical, current, confidence)
        if not all(value.is_floating_point() for value in tensors):
            raise ValueError("输入必须是浮点Tensor")
        if not all(value.device == historical.device for value in tensors):
            raise ValueError("输入必须位于同一设备")
        if not all(value.dtype == historical.dtype for value in tensors):
            raise ValueError("输入必须使用相同dtype")
        if not all(torch.isfinite(value).all() for value in tensors):
            raise ValueError("输入包含NaN或Inf")
        if not ((confidence >= 0) & (confidence <= 1)).all():
            raise ValueError("confidence必须位于[0,1]")

        gate_input = torch.cat(
            [historical, current, confidence],
            dim=-1,
        )
        learned_gate = torch.sigmoid(self.gate_network(gate_input))

        # 可靠性为0时不改写记忆。
        # 这是对Method中门控融合的明确实现选择。
        gate = confidence * learned_gate

        updated = historical + gate * (current - historical)

        return {
            "updated": updated,
            "gate": gate,
        }