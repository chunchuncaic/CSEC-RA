import math
from collections import defaultdict
from fractions import Fraction

import torch
from torch import nn
import torch.nn.functional as F


class PairEvidenceEncoder(nn.Module):
    def __init__(self, output_dim=256):
        super().__init__()
        self.output_dim = output_dim

        # Relation Slot512 + 配对外观1024 + 空间12
        # + 相对框位移4 + 运动有效比例1
        self.fusion = nn.Sequential(
            nn.Linear(1553, 256),
            nn.GELU(),
            nn.Linear(256, output_dim),
            nn.LayerNorm(output_dim),
        )
        # 持久主体、客体描述各512维。
        self.memory_fusion = nn.Sequential(
            nn.Linear(1024, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, output_dim),
        )
        # --- M6: EMA evidence channel ---
        # VISA (CVPR 2025) proves that an exponential-moving-average memory
        # M^{t+1} = (1-lambda) M^t + lambda v^t has variance
        #     Var[M] = lambda * Sigma / (2 - lambda)  ~=  lambda * Sigma / 2
        # i.e. far below the per-frame variance Sigma.  For a tail predicate the
        # few supporting frames are exactly the ones whose visual features are
        # the noisiest, so a low-variance anchor is what keeps them from being
        # drowned out by hundreds of "stable no-contact" frames.
        #
        # `ema_gate` starts at -4 so that sigmoid(-4) ~= 0.018: a freshly
        # constructed module (and any legacy checkpoint that lacks this key)
        # reproduces the original mean-pooling behaviour almost exactly.
        self.ema_gate = nn.Parameter(torch.tensor(-4.0))
        self.ema_decay = 0.1

    def tensor(self, value):
        parameter = next(self.parameters())
        return torch.as_tensor(
            value, device=parameter.device, dtype=parameter.dtype
        )

    def forward(
            self,
            graph,
            local_to_persistent,
            persistent_descriptors=None,
    ):
        object_index = {}
        for obj in graph["objects"]:
            for observation in obj["observations"]:
                key = (
                    obj["local_id"],
                    Fraction(observation["timestamp"]),
                )
                if key in object_index:
                    raise ValueError("同一局部实体存在重复时间观测")
                object_index[key] = observation

        groups = defaultdict(list)
        seen_observations = set()

        for row in graph["relation_observations"]:
            observation_id = tuple(row["observation_id"])
            if observation_id in seen_observations:
                raise ValueError("Relation Slot观测重复")
            seen_observations.add(observation_id)

            a = row["subject_local_id"]
            b = row["object_local_id"]
            if a not in local_to_persistent or b not in local_to_persistent:
                raise ValueError("关系端点缺少Persistent ID映射")

            pair = (local_to_persistent[a], local_to_persistent[b])
            if a == b or pair[0] == pair[1]:
                continue

            timestamp = Fraction(row["timestamp"])
            if (a, timestamp) not in object_index:
                raise ValueError("关系主体缺少同一时刻的实体观测")
            if (b, timestamp) not in object_index:
                raise ValueError("关系客体缺少同一时刻的实体观测")

            subject = object_index[(a, timestamp)]
            obj = object_index[(b, timestamp)]

            box_a = self.tensor(subject["box"])
            box_b = self.tensor(obj["box"])
            if box_a.shape != (4,) or box_b.shape != (4,):
                raise ValueError("实体框必须是4维")

            appearance = torch.cat([
                self.tensor(subject["appearance"]),
                self.tensor(obj["appearance"]),
            ])
            spatial = torch.cat([
                box_a,
                box_b,
                (box_b[:2] - box_a[:2]) / box_a[2:].clamp(min=1e-6),
                torch.log(
                    box_b[2:].clamp(min=1e-6)
                    / box_a[2:].clamp(min=1e-6)
                ),
            ])

            motion = box_a.new_zeros(4)
            motion_valid = False

            # 必须同时可用且来自相同时间区间。
            if subject.get("motion_valid") and obj.get("motion_valid"):
                ta = subject.get("previous_timestamp")
                tb = obj.get("previous_timestamp")
                if ta is not None and tb is not None:
                    if Fraction(ta) == Fraction(tb) and Fraction(ta) < timestamp:
                        da = subject.get("displacement")
                        db = obj.get("displacement")
                        if da is not None and db is not None:
                            motion = self.tensor(da) - self.tensor(db)
                            motion_valid = True

            probabilities = torch.cat([
                self.tensor(row["attention_prob"]),
                self.tensor(row["spatial_prob"]),
                self.tensor(row["contact_prob"]),
            ])
            relation_slot = self.tensor(row["relation_slot"])
            if probabilities.shape != (26,) or relation_slot.shape != (512,):
                raise ValueError("AG关系概率或Relation Slot维度错误")

            # 不使用subject固定为1的后处理分数作为真实可靠性。
            subject_confidence = self.tensor(
                subject["class_probs"]
            )[1:-1].max()
            object_confidence = self.tensor(
                obj["class_probs"]
            )[1:-1].max()

            reliability = (
                self.tensor(row["subject_pointer_score"])
                * self.tensor(row["object_pointer_score"])
                * subject_confidence
                * object_confidence
            )

            for value in (
                appearance, spatial, motion,
                probabilities, relation_slot, reliability,
            ):
                if not torch.isfinite(value).all():
                    raise ValueError("pair证据包含NaN或Inf")
            if not ((probabilities >= 0) & (probabilities <= 1)).all():
                raise ValueError("关系概率超出[0,1]")
            if not 0 <= float(reliability) <= 1:
                raise ValueError("观测可靠性超出[0,1]")

            groups[pair].append({
                "timestamp": timestamp,
                "source": observation_id,
                "relation": relation_slot,
                "appearance": appearance,
                "spatial": spatial,
                "motion": motion,
                "motion_valid": motion_valid,
                "probabilities": probabilities,
                "reliability": reliability,
            })

        result = {}
        for pair, rows in sorted(groups.items()):
            rows.sort(key=lambda row: (row["timestamp"], row["source"]))
            weights = torch.stack([row["reliability"] for row in rows])

            # 没有可靠证据时，不伪造均匀权重。
            # 历史pair随后由生命周期管理标记为missing。
            if float(weights.sum()) <= 1e-12:
                continue

            alpha = weights / weights.sum()

            def pool(key):
                values = torch.stack([row[key] for row in rows])
                return (alpha[:, None] * values).sum(0)

            z = pool("relation")
            appearance = pool("appearance")
            spatial = pool("spatial")
            auxiliary_probs = pool("probabilities")

            # --- M6: gated EMA channel over the same sorted frames ---
            gate = torch.sigmoid(self.ema_gate)
            decay = float(self.ema_decay)
            relation_stack = torch.stack([row["relation"] for row in rows])
            ema = relation_stack[0]
            for index in range(1, relation_stack.shape[0]):
                ema = (1.0 - decay) * ema + decay * relation_stack[index]
            z = (1.0 - gate) * z + gate * ema

            probability_stack = torch.stack(
                [row["probabilities"] for row in rows]
            )
            ema_prob = probability_stack[0]
            for index in range(1, probability_stack.shape[0]):
                ema_prob = (1.0 - decay) * ema_prob + decay * probability_stack[index]
            auxiliary_probs = (1.0 - gate) * auxiliary_probs + gate * ema_prob

            # --- M3: peak-preserving evidence channel ---
            # `pool` above is a reliability-weighted MEAN over the frames of
            # this block. A pair usually stays visible for hundreds of frames
            # while a rare predicate (e.g. `twisting`) is only supported by a
            # handful of them, so the mean washes that evidence out and even
            # reinforces the dominant "stable / no-contact" prior.
            #
            # We therefore keep a second channel: convert each frame's 26-d
            # predicate probability back to a logit and take a smooth max
            # (logsumexp - log T). Smooth rather than hard max so the gradient
            # is well behaved and a single noisy frame cannot dominate.
            frame_probs = torch.stack(
                [row["probabilities"] for row in rows]
            )
            clamped = frame_probs.clamp(1e-6, 1.0 - 1e-6)
            frame_logits = torch.log(clamped) - torch.log1p(-clamped)
            peak_logit = (
                torch.logsumexp(frame_logits, dim=0)
                - math.log(frame_logits.shape[0])
            )

            mask = self.tensor([row["motion_valid"] for row in rows])
            motion_weights = alpha * mask
            motion_mass = motion_weights.sum()

            if float(motion_mass) > 0:
                motion_values = torch.stack([row["motion"] for row in rows])
                motion = (
                    motion_weights[:, None] * motion_values
                ).sum(0) / motion_mass
            else:
                motion = z.new_zeros(4)

            fused_input = torch.cat([
                F.normalize(z, dim=0),
                F.normalize(appearance[:512], dim=0),
                F.normalize(appearance[512:], dim=0),
                spatial,
                motion,
                motion_mass.reshape(1),
            ])

            local_x = self.fusion(fused_input)
            memory_used = persistent_descriptors is not None

            if memory_used:
                if any(
                        pid not in persistent_descriptors for pid in pair
                ):
                    raise ValueError("当前pair缺少持久实体描述")

                subject_memory = self.tensor(
                    persistent_descriptors[pair[0]]
                )
                object_memory = self.tensor(
                    persistent_descriptors[pair[1]]
                )

                for descriptor in (subject_memory, object_memory):
                    if descriptor.shape != (512,):
                        raise ValueError("持久实体描述必须为512维")
                    if not torch.isfinite(descriptor).all():
                        raise ValueError("持久实体描述包含NaN或Inf")

                memory_input = torch.cat([
                    F.normalize(subject_memory, dim=0),
                    F.normalize(object_memory, dim=0),
                ])

                # 初始采用较小残差，保留原局部证据路径。
                # 0.1是本版实现配置，后续需要消融验证。
                x = local_x + 0.1 * self.memory_fusion(memory_input)
            else:
                # 保留独立局部编码检查的调用兼容性。
                x = local_x

            # eta两列：类别概率、观测可靠性。
            # 低类别概率不自动等于低观测可靠性。
            reliability = (alpha * weights).sum()
            eta = torch.stack([
                auxiliary_probs,
                reliability.expand_as(auxiliary_probs),
            ], dim=-1)

            result[pair] = {
                "x": x,
                "persistent_memory_used": memory_used,
                "eta": eta,
                "auxiliary_probs": auxiliary_probs,
                "peak_logit": peak_logit,
                "relation_summary": z,
                "motion": motion,
                "motion_valid_mass": motion_mass,
                "weights": alpha,
                "sources": [row["source"] for row in rows],
                "timestamps": [str(row["timestamp"]) for row in rows],
                "first_seen": rows[0]["timestamp"],
                "last_seen": rows[-1]["timestamp"],
            }

        return result