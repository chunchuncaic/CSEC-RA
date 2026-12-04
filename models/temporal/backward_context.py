"""倒序上下文编码，不负责边界判定或场景划分。"""

import torch
from torch import nn


class BackwardContextEncoder(nn.Module):
    # 这些标签来自 ForwardStage.pair_lifecycle。
    # 统计的是本块标签数量，不把连续missing当成多次消失事件。
    LIFECYCLE_LABELS = (
        "new",
        "matched",
        "missing",
        "reappeared",
        "archived",
        "reinitialized",
    )

    def __init__(
        self,
        visual_dim=1024,
        object_dim=512,
        pair_dim=256,
        predicate_dim=64,
        num_predicates=26,
        hidden_dim=256,
    ):
        super().__init__()
        self.visual_dim = visual_dim
        self.object_dim = object_dim
        self.pair_dim = pair_dim
        self.predicate_dim = predicate_dim
        self.num_predicates = num_predicates
        self.hidden_dim = hidden_dim

        self.predicate_embedding = nn.Embedding(num_predicates, 32)

        # 先逐类别编码，再池化，避免直接平均原始差分。
        self.predicate_change = nn.Sequential(
            nn.Linear(predicate_dim + 1 + 32, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )

        # 每个pair分别融合：
        # 共享记忆差分、类别变化摘要、时间间隔、自己的生命周期标签。
        self.pair_change = nn.Sequential(
            nn.Linear(
                pair_dim + 128 + 1 + len(self.LIFECYCLE_LABELS),
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.lifecycle_encoder = nn.Sequential(
            nn.Linear(len(self.LIFECYCLE_LABELS), 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )

        self.dynamics_fusion = nn.Sequential(
            nn.Linear(hidden_dim + 64 + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # 两个额外标记分别表示视觉、实体摘要是否有效。
        self.context_fusion = nn.Sequential(
            nn.Linear(
                visual_dim + object_dim + hidden_dim + 2,
                hidden_dim,
            ),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.backward_gru = nn.GRUCell(hidden_dim, hidden_dim)

    def _tensor(self, value):
        parameter = next(self.parameters())
        return torch.as_tensor(
            value,
            dtype=parameter.dtype,
            device=parameter.device,
        )

    def _checked(self, value, shape, name):
        tensor = self._tensor(value)
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(
                f"{name}形状错误：{tuple(tensor.shape)}，应为{shape}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}包含NaN或Inf")
        return tensor

    def encode_dynamics(self, forward_result):
        observed = forward_result["observed_relations"]
        lifecycle = forward_result["pair_lifecycle"]

        label_to_index = {
            label: index
            for index, label in enumerate(self.LIFECYCLE_LABELS)
        }
        counts = [0.0] * len(self.LIFECYCLE_LABELS)

        for pair, label in lifecycle.items():
            if label not in label_to_index:
                raise ValueError(f"未知生命周期标签：{label}")
            counts[label_to_index[label]] += 1.0

        if not set(observed).issubset(lifecycle):
            raise ValueError("当前关系缺少对应的生命周期标签")

        changes = []

        for pair, relation in observed.items():
            label = lifecycle[pair]
            dynamics = relation["dynamics"]

            if label not in (
                "new", "matched", "reappeared", "reinitialized"
            ):
                raise ValueError(
                    f"当前有观测的pair具有不一致的生命周期：{label}"
                )

            # 新pair或重新初始化的pair没有可比较历史。
            if not dynamics["valid"]:
                if label not in ("new", "reinitialized"):
                    raise ValueError("匹配或重现的pair缺少有效历史差分")
                continue

            if label not in ("matched", "reappeared"):
                raise ValueError("新初始化的pair不能提供历史差分")

            dm = self._checked(
                dynamics["delta_m"],
                (self.pair_dim,),
                "delta_m",
            )
            dq = self._checked(
                dynamics["delta_q"],
                (self.num_predicates, self.predicate_dim),
                "delta_q",
            )
            dp = self._checked(
                dynamics["delta_probs"],
                (self.num_predicates,),
                "delta_probs",
            )
            gap = self._checked(
                dynamics["gap_seconds"], (), "gap_seconds"
            )
            if float(gap) <= 0:
                raise ValueError("有效关系差分的时间间隔必须大于0")

            predicate_input = torch.cat([
                dq,
                dp[:, None],
                self.predicate_embedding.weight,
            ], dim=-1)

            predicate_summary = self.predicate_change(
                predicate_input
            ).mean(dim=0)

            # 标签先与当前pair的变化绑定，再进行pair之间的池化。
            event = dm.new_zeros(len(self.LIFECYCLE_LABELS))
            event[label_to_index[label]] = 1.0

            pair_input = torch.cat([
                dm,
                predicate_summary,
                torch.log1p(gap).reshape(1),
                event,
            ])
            changes.append(self.pair_change(pair_input))

        change_summary = (
            torch.stack(changes).mean(dim=0)
            if changes
            else self._tensor([0.0] * self.hidden_dim)
        )

        # 保留块级生命周期摘要：
        # 新出现、完全缺失等pair没有差分，但其存在仍是有效信息。
        # counts是本块状态标签数量，不是“新发生事件”的累计次数。
        event_summary = self.lifecycle_encoder(
            torch.log1p(self._tensor(counts))
        )

        valid_flag = self._tensor([float(bool(changes))])
        encoded = self.dynamics_fusion(torch.cat([
            change_summary,
            event_summary,
            valid_flag,
        ]))

        return {
            "relation_dynamics": encoded,
            "comparable_pair_count": len(changes),
            "lifecycle_counts": self._tensor(counts),
        }

    def encode_block(self, block):
        """
        block由后续输入适配器构造，字段：
          visual_summary: [visual_dim]
          visual_valid: bool
          object_summary: [object_dim]
          object_valid: bool
          forward_result: 原正序块结果

        空摘要由适配器提供零向量，并将对应valid设为False。
        """
        visual = self._checked(
            block["visual_summary"],
            (self.visual_dim,),
            "visual_summary",
        )
        objects = self._checked(
            block["object_summary"],
            (self.object_dim,),
            "object_summary",
        )

        if not isinstance(block["visual_valid"], bool):
            raise ValueError("visual_valid必须为bool")
        if not isinstance(block["object_valid"], bool):
            raise ValueError("object_valid必须为bool")

        visual_valid = block["visual_valid"]
        object_valid = block["object_valid"]

        # 无效输入不参与数值摘要；显式保留缺失标记。
        if not visual_valid:
            visual = torch.zeros_like(visual)
        if not object_valid:
            objects = torch.zeros_like(objects)

        dynamics = self.encode_dynamics(block["forward_result"])
        context = self.context_fusion(torch.cat([
            visual,
            objects,
            dynamics["relation_dynamics"],
            self._tensor([
                float(visual_valid),
                float(object_valid),
            ]),
        ]))

        return {
            **dynamics,
            "block_context": context,
        }

    def forward(self, blocks):
        """输入按时间正序排列，输出也保持正序排列。"""
        if not blocks:
            return []

        video_key = tuple(blocks[0]["forward_result"]["video_key"])
        for index, block in enumerate(blocks):
            result = block["forward_result"]
            if result["block_id"] != index:
                raise ValueError("Block必须从0开始连续按正序输入")
            if tuple(result["video_key"]) != video_key:
                raise ValueError("不能混入其他视频的Block")

        encoded = [self.encode_block(block) for block in blocks]

        # 每次调用独立初始化，不在不同视频间共享上下文。
        future = self._tensor([0.0] * self.hidden_dim)
        outputs = [None] * len(blocks)

        for index in range(len(blocks) - 1, -1, -1):
            row = encoded[index]

            # 此时future是u_{k+1}，尚未包含当前块。
            future_context = future
            current_context = self.backward_gru(
                row["block_context"].unsqueeze(0),
                future_context.unsqueeze(0),
            ).squeeze(0)

            outputs[index] = {
                "block_id": index,
                **row,
                "future_context": future_context,
                "backward_context": current_context,
            }
            future = current_context

        return outputs