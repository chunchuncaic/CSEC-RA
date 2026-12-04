"""MovieChat-SSeg 3.3：镜头级多模态场景边界模型。

网络很小，但每一处设计都对应 3.3 的论文卖点：

* **反向 GRU**：场景归属天然是"向后看"的——判断当前镜头是不是一个场景的
  收尾，取决于它**后面**还有没有属于同一场景的内容。所以按时间倒序跑
  GRUCell，让每个镜头都带上一份"未来上下文"。
* **CLIP 全局视觉**：补 Kinetics/DINO 类特征看不见的东西——色调、地点、
  氛围这类慢变量，正好是场景层的判据，镜头层未必看得出。
* **两种输入模式**：
  - 纯基线（只用 CLIP）：512 → Linear(512,256) → GRU；
  - Ours（多模态）：cat([Linear(512,256)(CLIP), 3.2 关系动力学 256]) → 512
    → Linear(512,256) → GRU。
  两条路的 GRU 输入维度都是 256，且单模态时也保留一层同构 Linear，
  参数量可比，消融里看到的差异才能归因到"多了模态"而不是"多了参数"。

输出与 GT 口径严格对齐：``boundary_label[i] == 1`` 表示**镜头 i 是它所属
场景的最后一个镜头**（边界落在 i 之后）。这一点经 1000 路视频全量校验确认
（见 ``scripts/verify_boundary_alignment.py``）。
"""

import torch
from torch import nn


class MultimodalSceneSegmenter(nn.Module):
    """镜头序列 → 每个镜头的"场景收尾"概率。"""

    def __init__(
        self,
        clip_dim=512,
        relation_dim=256,
        hidden_dim=256,
        use_clip=True,
        use_relation_dynamics=True,
    ):
        super().__init__()
        if not (use_clip or use_relation_dynamics):
            raise ValueError("至少需要一种输入模态：CLIP 或 3.2 关系动力学")

        self.use_clip = use_clip
        self.use_relation_dynamics = use_relation_dynamics
        self.clip_dim = clip_dim
        self.relation_dim = relation_dim
        self.hidden_dim = hidden_dim

        self.clip_proj = nn.Linear(clip_dim, hidden_dim) if use_clip else None

        parts = []
        if use_clip:
            parts.append(hidden_dim)
        if use_relation_dynamics:
            parts.append(relation_dim)
        self.fusion_in_dim = sum(parts)
        self.fusion = nn.Sequential(
            nn.Linear(self.fusion_in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.backward_gru = nn.GRUCell(hidden_dim, hidden_dim)

        # 每个镜头的判据 = 自身融合特征 + 严格未来上下文 + 时长线索
        self.boundary_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def fuse(self, clip_features, relation_features):
        """把可用模态拼成 GRU 输入序列，形状 [T, hidden_dim]。"""
        parts = []
        if self.use_clip:
            if clip_features is None:
                raise ValueError("开启了 CLIP 分支但没有传入 CLIP 特征")
            if clip_features.shape[-1] != self.clip_dim:
                raise ValueError(
                    f"CLIP 特征维度应为 {self.clip_dim}，"
                    f"实际是 {clip_features.shape[-1]}"
                )
            parts.append(self.clip_proj(clip_features))
        if self.use_relation_dynamics:
            if relation_features is None:
                raise ValueError("开启了关系动力学分支但没有传入 3.2 特征")
            if relation_features.shape[-1] != self.relation_dim:
                raise ValueError(
                    f"3.2 特征维度应为 {self.relation_dim}，"
                    f"实际是 {relation_features.shape[-1]}"
                )
            parts.append(relation_features)

        if len(parts) == 1:
            return self.fusion(parts[0])
        return self.fusion(torch.cat(parts, dim=-1))

    def encode_futures(self, inputs):
        """倒序跑 GRU。

        返回长度 T+1 的列表；``futures[i]`` 是**严格位于第 i 个镜头之后**
        的镜头（i+1 .. T-1）压缩出的上下文，``futures[T]`` 为零向量。
        """
        futures = [None] * (inputs.shape[0] + 1)
        futures[inputs.shape[0]] = inputs.new_zeros(self.hidden_dim)
        for index in range(inputs.shape[0] - 1, -1, -1):
            futures[index] = self.backward_gru(
                inputs[index].unsqueeze(0),
                futures[index + 1].unsqueeze(0),
            ).squeeze(0)
        return futures

    def forward_batch(self, clip_features=None, relation_features=None,
                     durations=None, mask=None):
        """批量版前向，输入输出都多一个 batch 维。

        ``mask[b, t]`` 为 True 表示第 b 路视频的第 t 个镜头是真实存在的；
        padding 位必须被屏蔽，否则补的零向量会被 GRU 当成真实镜头读进去，
        序列越短的视频被污染得越厉害。
        """
        inputs = self.fuse(clip_features, relation_features)
        length = inputs.shape[1]
        if mask is None:
            mask = torch.ones(
                inputs.shape[0], length, dtype=torch.bool, device=inputs.device
            )
        if durations is None:
            scale = inputs.new_zeros(inputs.shape[0], length)
        else:
            scale = torch.log1p(
                torch.as_tensor(
                    durations, dtype=inputs.dtype, device=inputs.device
                ).clamp_min(0.0)
            )

        # 倒序累积：states[t] 压缩了第 t..T-1 个镜头，
        # 因此判定第 t 个镜头要用 states[t+1]，即"严格未来"。
        # 这里必须攒成列表再 stack——直接对 [B, T+1, H] 的缓冲做原地写入会
        # 破坏 autograd 的计算图，反向传播会报 version counter 不匹配。
        states = [None] * (length + 1)
        states[length] = inputs.new_zeros(inputs.shape[0], self.hidden_dim)
        for index in range(length - 1, -1, -1):
            step = self.backward_gru(inputs[:, index], states[index + 1])
            keep = mask[:, index].unsqueeze(1)
            states[index] = torch.where(keep, step, states[index + 1])
        futures = torch.stack(states, dim=1)

        vector = torch.cat([
            inputs,
            futures[:, 1:],
            scale.unsqueeze(-1),
        ], dim=-1)
        return self.boundary_head(vector).squeeze(-1)

    def forward(self, clip_features=None, relation_features=None,
                durations=None):
        """返回每个镜头的场景收尾 logit，形状 [T]。"""
        inputs = self.fuse(clip_features, relation_features)
        length = inputs.shape[0]

        if durations is None:
            scale = inputs.new_zeros(length)
        else:
            scale = torch.log1p(
                torch.as_tensor(
                    durations, dtype=inputs.dtype, device=inputs.device
                ).clamp_min(0.0)
            )

        futures = self.encode_futures(inputs)
        logits = []
        for index in range(length):
            vector = torch.cat([
                inputs[index],
                futures[index + 1],
                scale[index].reshape(1),
            ])
            logits.append(self.boundary_head(vector).squeeze(-1))
        return torch.stack(logits)
