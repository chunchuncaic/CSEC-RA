"""块内、块间边界预测，以及子场景候选评分。"""

import torch
from torch import nn


def mlp(input_dim, output_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 256),
        nn.GELU(),
        nn.Linear(256, output_dim),
    )


def select_peaks(times, scores, threshold, min_gap_seconds):
    """平台取第一个峰；再按分数执行时间距离抑制。"""
    if len(times) != len(scores):
        raise ValueError("时间和分数数量不一致")

    candidates = []
    for index, score in enumerate(scores):
        left = scores[index - 1] if index > 0 else -1.0
        right = scores[index + 1] if index + 1 < len(scores) else -1.0
        if score >= threshold and score > left and score >= right:
            candidates.append(index)

    kept = []
    for index in sorted(candidates, key=lambda i: (-scores[i], times[i])):
        if all(
            abs(float(times[index] - times[j])) >= min_gap_seconds
            for j in kept
        ):
            kept.append(index)

    return sorted(kept, key=lambda i: times[i])


class SceneBoundaryHeads(nn.Module):
    def __init__(self, visual_dim=1024, hidden_dim=256):
        super().__init__()
        self.visual_dim = visual_dim
        self.hidden_dim = hidden_dim

        # h、未来上下文、场景原型、关系动态、原型有效标记。
        self.coarse_head = mlp(hidden_dim * 4 + 1, 1)

        # 视觉变化、当前局部实体证据、关系动态、未来上下文、时间间隔。
        self.fine_head = mlp(visual_dim + 555 + hidden_dim * 2 + 1, 1)

        # 左右块上下文、界面两侧视觉变化、时间间隔。
        self.interface_head = mlp(hidden_dim * 2 + visual_dim + 1, 1)

        # 当前与后续关系动态、当前块上下文、未来上下文。
        self.subscene_head = mlp(hidden_dim * 4, 1)

        # Relation Slot512 + 原始谓词概率26。
        self.segment_relation_encoder = mlp(538, hidden_dim)

        # 视觉、实体、片段关系，以及实体/关系有效标记。
        self.prototype_head = mlp(
            visual_dim + 512 + hidden_dim + 2, hidden_dim
        )

    def tensor(self, value):
        parameter = next(self.parameters())
        return torch.as_tensor(
            value, device=parameter.device, dtype=parameter.dtype
        )

    def coarse(self, block, context, prototype):
        valid = prototype is not None
        proto = (
            prototype if valid
            else context["block_context"].new_zeros(self.hidden_dim)
        )
        vector = torch.cat([
            context["block_context"],
            context["future_context"],
            proto,
            context["relation_dynamics"],
            self.tensor([float(valid)]),
        ])
        return self.coarse_head(vector).squeeze(-1).sigmoid()

    def fine(self, block, context):
        if len(block["times"]) < 2:
            return context["block_context"].new_empty(0)

        visual = self.tensor(block["visuals"])
        local = self.tensor(block["local_features"])
        count = len(block["times"]) - 1

        gaps = self.tensor([
            float(b - a)
            for a, b in zip(block["times"][:-1], block["times"][1:])
        ])
        if not (gaps > 0).all():
            raise ValueError("精细边界输入时间必须递增")

        vector = torch.cat([
            visual[1:] - visual[:-1],
            local[1:],
            context["relation_dynamics"].expand(count, -1),
            context["future_context"].expand(count, -1),
            gaps.log1p()[:, None],
        ], dim=-1)
        return self.fine_head(vector).squeeze(-1).sigmoid()

    def interface(self, left, right, left_context, right_context):
        # 空块不能虚构界面两侧的视觉观测。
        if not left["times"] or not right["times"]:
            return None

        gap = float(right["times"][0] - left["times"][-1])
        if gap <= 0:
            raise ValueError("界面两侧时间错误")

        difference = self.tensor(
            right["visuals"][0] - left["visuals"][-1]
        )
        vector = torch.cat([
            left_context["block_context"],
            right_context["block_context"],
            difference,
            self.tensor([gap]).log1p(),
        ])
        return self.interface_head(vector).squeeze(-1).sigmoid()

    def subscene(self, left_context, right_context):
        vector = torch.cat([
            left_context["relation_dynamics"],
            right_context["relation_dynamics"],
            left_context["block_context"],
            left_context["future_context"],
        ])
        return self.subscene_head(vector).squeeze(-1).sigmoid()

    def segment_prototype(self, block, context, start, end):
        # 保留context参数以兼容调用方，但原型不再读取整块上下文。
        indices = [
            index for index, timestamp in enumerate(block["times"])
            if start <= timestamp < end
        ]
        if not indices:
            return None, 0

        visual = self.tensor(block["visuals"][indices]).mean(0)
        local = self.tensor(block["local_features"][indices])
        visible = local[:, -1] > 0
        object_valid = bool(visible.any())

        objects = (
            local[visible, :512].mean(0)
            if object_valid else local.new_zeros(512)
        )

        # 先按时间筛选，再编码。片段外关系不能进入原型。
        rows = [
            row for row in block["relation_evidence"]
            if start <= row["timestamp"] < end
        ]
        relation_valid = bool(rows)

        if relation_valid:
            features = torch.stack([
                self.tensor(row["features"]) for row in rows
            ])
            if (
                features.ndim != 2
                or features.shape[1] != 538
                or not torch.isfinite(features).all()
            ):
                raise ValueError("片段关系证据格式错误")

            # 同一时刻先聚合多个Slot，再聚合时间，
            # 避免某一帧仅因Slot较多而占据更大权重。
            encoded = self.segment_relation_encoder(features)
            groups = {}
            for index, row in enumerate(rows):
                groups.setdefault(row["timestamp"], []).append(index)

            relation = torch.stack([
                encoded[indices_at_time].mean(0)
                for indices_at_time in groups.values()
            ]).mean(0)
        else:
            relation = visual.new_zeros(self.hidden_dim)

        vector = torch.cat([
            visual,
            objects,
            relation,
            self.tensor([
                float(object_valid),
                float(relation_valid),
            ]),
        ])

        return self.prototype_head(vector), len(indices)