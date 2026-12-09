import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from models.temporal.object_update import ObjectMemoryUpdater
from util.parallel_stage import box_iou_one


@dataclass
class ObjectMemoryConfig:
    appearance_weight: float = 0.6
    category_weight: float = 0.3
    spatial_weight: float = 0.1
    spatial_time_scale: float = 2.0

    rejection_cost: float = 0.35
    min_appearance_cosine: float = 0.3
    min_category_similarity: float = 0.1

    temporal_tolerance: float = 30.0
    endpoint_observations: int = 5


def solve_assignment(cost, rejection_cost):
    """
    cost: [当前实体数, 历史实体数]
    无效匹配用inf表示。

    每个当前实体都有独立dummy列，允许不匹配。
    返回：{当前行号: 历史列号}
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or np.isnan(cost).any():
        raise ValueError("匹配代价必须是无NaN的二维矩阵")

    rows, columns = cost.shape
    if rows == 0 or columns == 0:
        return {}

    # 超过拒绝阈值的边在分配前就禁用。
    valid = np.isfinite(cost) & (cost < rejection_cost)
    real = np.where(valid, cost, np.inf)

    dummy = np.full((rows, rows), np.inf)
    np.fill_diagonal(dummy, rejection_cost)
    augmented = np.concatenate([real, dummy], axis=1)

    row_indices, column_indices = linear_sum_assignment(augmented)

    return {
        int(row): int(column)
        for row, column in zip(row_indices, column_indices)
        if column < columns and valid[row, column]
    }


class ObjectMemory(nn.Module):
    """
    一个实例只处理一个视频，Block必须按顺序输入。

    video_key = ("AG", split, video_name)

    全局身份：
        (video_key, persistent_id)

    updater是可训练模块。
    Hungarian分配本身不可微，但匹配后的描述更新保留梯度。
    """

    def __init__(self, video_key, video_id, config=None, updater=None):
        super().__init__()

        if not isinstance(video_key, tuple) or len(video_key) != 3:
            raise ValueError("video_key必须是(dataset, split, video_name)")

        self.video_key = video_key
        self.video_id = video_id
        self.config = config or ObjectMemoryConfig()
        self.updater = updater or ObjectMemoryUpdater()
        self.entries = {}
        self.next_pid = 0
        self.next_block_id = 0
        self.previous_end = Fraction(0)
        # Set by the first successful `update`; guards below only apply then.
        self.previous_block_id = -1
        self.started = False

        c = self.config
        weights = (
            c.appearance_weight,
            c.category_weight,
            c.spatial_weight,
        )
        if any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("匹配权重必须有限且非负")
        if c.appearance_weight + c.category_weight <= 0:
            raise ValueError("外观和类别权重不能同时为零")
        if not 0 < c.rejection_cost <= 1:
            raise ValueError("rejection_cost必须在(0,1]")
        if not -1 <= c.min_appearance_cosine <= 1:
            raise ValueError("外观阈值必须在[-1,1]")
        if not 0 <= c.min_category_similarity <= 1:
            raise ValueError("类别阈值必须在[0,1]")
        if c.temporal_tolerance <= 0 or c.spatial_time_scale <= 0:
            raise ValueError("时间参数必须为正")
        if c.endpoint_observations < 1:
            raise ValueError("endpoint_observations必须为正")

    def _tensor(self, value):
        parameter = next(self.updater.parameters())
        return torch.as_tensor(
            value, device=parameter.device, dtype=parameter.dtype
        ).clone()

    def _summarize(self, obj, start, end):
        observations = obj["observations"]
        if not observations:
            raise ValueError("局部实体缺少观测")

        times = [
            Fraction(row["timestamp"]) for row in observations
        ]
        if not all(start <= t < end for t in times):
            raise ValueError("实体观测超出当前Block")
        if not all(a < b for a, b in zip(times, times[1:])):
            raise ValueError("实体观测必须严格按时间排列")

        features = torch.stack([
            self._tensor(row["appearance"]) for row in observations
        ])
        probabilities = torch.stack([
            self._tensor(row["class_probs"]) for row in observations
        ])
        boxes = torch.stack([
            self._tensor(row["box"]) for row in observations
        ])

        if features.shape != (
            len(observations), self.updater.feature_dim
        ):
            raise ValueError("实体外观维度错误")
        if probabilities.shape != (len(observations), 38):
            raise ValueError("当前Object Memory适配AG的38维类别分布")
        if boxes.shape != (len(observations), 4):
            raise ValueError("实体框形状错误")

        for value in (features, probabilities, boxes):
            if not torch.isfinite(value).all():
                raise ValueError("实体观测包含NaN或Inf")
        if (probabilities < 0).any():
            raise ValueError("类别概率不能为负")
        if not torch.allclose(
            probabilities.sum(-1),
            torch.ones_like(probabilities[:, 0]),
            atol=1e-4, rtol=1e-4,
        ):
            raise ValueError("类别分布总和必须为1")
        if not (boxes[:, 2:] > 0).all():
            raise ValueError("框宽高必须为正")

        n = self.config.endpoint_observations
        first_feature = features[:n].mean(0)
        last_feature = features[-n:].mean(0)

        if first_feature.norm() <= 1e-8 or last_feature.norm() <= 1e-8:
            raise ValueError("实体描述近似为零，无法可靠匹配")

        first_probs = probabilities[:n].mean(0)
        last_probs = probabilities[-n:].mean(0)

        # 类别匹配只比较AG有效类别1..36。
        # 完整分布仍保留；不把背景概率归一化后丢掉。
        first_category = first_probs[1:-1]
        last_category = last_probs[1:-1]
        if first_category.sum() <= 1e-12:
            raise ValueError("缺少有效前景类别概率")
        if last_category.sum() <= 1e-12:
            raise ValueError("缺少有效前景类别概率")

        first_category = first_category / first_category.sum()
        last_category = last_category / last_category.sum()

        # 工程初值：块尾观测中，最可信有效类别的平均概率。
        confidence = probabilities[-n:, 1:-1].max(-1).values.mean()

        return {
            "local_id": obj["local_id"],
            "first_time": times[0],
            "last_time": times[-1],
            "first_feature": first_feature,
            "last_feature": last_feature,
            "first_category": first_category,
            "last_category": last_category,
            "class_probs": last_probs,
            "first_box": boxes[0],
            "last_box": boxes[-1],
            "confidence": confidence,
        }

    def _cost_matrix(self, summaries, eligible_ids):
        """向量化代价矩阵（原为 O(N*M) Python 双重循环）。"""
        rows = len(summaries)
        cols = len(eligible_ids)
        cost = np.full((rows, cols), np.inf)

        if rows == 0 or cols == 0:
            return cost

        c = self.config

        with torch.no_grad():
            device = summaries[0]["first_feature"].device
            dtype = summaries[0]["first_feature"].dtype

            # --- 当前对象 [N, ...] ---
            feat = torch.stack(
                [s["first_feature"].to(device) for s in summaries]
            )
            cat = torch.stack(
                [s["first_category"].to(device) for s in summaries]
            )
            box = torch.stack(
                [s["first_box"].to(device) for s in summaries]
            )
            first_time = torch.tensor(
                [float(s["first_time"]) for s in summaries],
                device=device, dtype=dtype,
            ).unsqueeze(1)                                  # [N,1]

            # --- 历史持久对象 [M, ...] ---
            desc = torch.stack(
                [self.entries[pid]["descriptor"].to(device)
                 for pid in eligible_ids]
            )
            catd = torch.stack(
                [self.entries[pid]["category_distribution"].to(device)
                 for pid in eligible_ids]
            )
            lbox = torch.stack(
                [self.entries[pid]["last_box"].to(device)
                 for pid in eligible_ids]
            )
            last_seen = torch.tensor(
                [float(self.entries[pid]["last_seen"])
                 for pid in eligible_ids],
                device=device, dtype=dtype,
            ).unsqueeze(0)                                  # [1,M]

            # --- gap [N,M] ---
            gap = first_time - last_seen
            valid = (gap > 0) & (gap <= float(c.temporal_tolerance))

            # --- cosine [N,M] ---
            cosine = F.cosine_similarity(
                feat.unsqueeze(1), desc.unsqueeze(0), dim=-1
            ).clamp(-1.0, 1.0)

            # --- Bhattacharyya 类别相似度 [N,M] ---
            category = torch.sqrt(
                torch.clamp(cat.unsqueeze(1) * catd.unsqueeze(0), min=0.0)
            ).sum(-1).clamp(0.0, 1.0)

            # --- IoU [N,M]（cxcywh） ---
            a0 = box[:, :2] - box[:, 2:] / 2
            a1 = box[:, :2] + box[:, 2:] / 2
            b0 = lbox[:, :2] - lbox[:, 2:] / 2
            b1 = lbox[:, :2] + lbox[:, 2:] / 2
            inter = (
                torch.minimum(a1.unsqueeze(1), b1.unsqueeze(0))
                - torch.maximum(a0.unsqueeze(1), b0.unsqueeze(0))
            ).clamp(min=0).prod(-1)
            area_a = box[:, 2:].clamp(min=0).prod(-1).unsqueeze(1)
            area_b = lbox[:, 2:].clamp(min=0).prod(-1).unsqueeze(0)
            overlap = inter / (area_a + area_b - inter).clamp(min=1e-8)
            overlap = overlap.clamp(0.0, 1.0)

            # --- 三项加权代价 ---
            spatial_weight = c.spatial_weight * torch.exp(
                -gap / float(c.spatial_time_scale)
            )
            denominator = (
                c.appearance_weight + c.category_weight + spatial_weight
            )
            value = (
                c.appearance_weight * (1.0 - cosine) / 2.0
                + c.category_weight * (1.0 - category)
                + spatial_weight * (1.0 - overlap)
            ) / denominator

            # --- 三个过滤条件（与原实现逐点判定等价） ---
            keep = (
                valid
                & (cosine >= float(c.min_appearance_cosine))
                & (category >= float(c.min_category_similarity))
            )
            value = torch.where(
                keep, value, torch.full_like(value, float("inf"))
            )

            return value.detach().to("cpu").numpy()

    def update(self, graph):
        key = (
            graph["dataset"], graph["split"], graph["video_name"]
        )
        if key != self.video_key or graph["video_id"] != self.video_id:
            raise ValueError("不能混入其他视频或数据划分")
        if graph.get("schema_version") != 2:
            raise ValueError("Object Memory要求并行v2图")

        block_id = graph["block_id"]
        start = Fraction(graph["start_seconds"])
        end = Fraction(graph["end_seconds"])

        # Blocks that carry no annotated frame are dropped by the subsampled
        # cache (`build_filtered_cache.py`), so the surviving sequence may start
        # at a non-zero id and contain temporal gaps.  We therefore require only
        # strictly-increasing ids and non-overlapping intervals.  This relaxed
        # protocol is used identically in training and evaluation.
        if self.started and block_id <= self.previous_block_id:
            raise ValueError("Block必须按ID递增更新，禁止重复或回退")
        if end <= start:
            raise ValueError("Block时间区间无效")
        if self.started and start < self.previous_end:
            raise ValueError("Block时间区间重叠或回退")

        summaries = [
            self._summarize(obj, start, end)
            for obj in graph["objects"]
        ]
        local_ids = [row["local_id"] for row in summaries]
        if len(local_ids) != len(set(local_ids)):
            raise ValueError("存在重复local_id")

        eligible_ids = sorted(
            pid for pid, entry in self.entries.items()
            if entry["status"] != "archived"
        )
        cost = self._cost_matrix(summaries, eligible_ids)
        matched = solve_assignment(cost, self.config.rejection_cost)

        # 浅拷贝各条记录；Tensor更新采用新Tensor，不原地修改旧记忆。
        entries = {
            pid: dict(entry) for pid, entry in self.entries.items()
        }
        next_pid = self.next_pid
        mapping = {}
        decisions = {}
        gates = {}

        matched_rows = sorted(matched)
        updated_descriptors = {}
        if matched_rows:
            historical = torch.stack([
                self.entries[eligible_ids[matched[row]]]["descriptor"]
                for row in matched_rows
            ])
            current = torch.stack([
                summaries[row]["last_feature"] for row in matched_rows
            ])
            confidence = torch.stack([
                summaries[row]["confidence"] for row in matched_rows
            ]).reshape(-1, 1)

            result = self.updater(historical, current, confidence)
            for batch_index, row in enumerate(matched_rows):
                updated_descriptors[row] = result["updated"][batch_index]
                gates[row] = result["gate"][batch_index]

        for row, current in enumerate(summaries):
            local_id = current["local_id"]

            if row in matched:
                pid = eligible_ids[matched[row]]
                entry = entries[pid]
                descriptor = updated_descriptors[row]

                # 类别分布用描述门的平均强度更新并重新归一化。
                rate = gates[row].mean()
                category = (
                    (1 - rate) * entry["category_distribution"]
                    + rate * current["last_category"]
                )
                category = category / category.sum().clamp(min=1e-12)

                decision = "matched"
                match_cost = float(cost[row, matched[row]])
                observed_blocks = entry["observed_blocks"] + 1
                first_seen = entry["first_seen"]
            else:
                pid = next_pid
                next_pid += 1
                descriptor = current["last_feature"]
                category = current["last_category"]
                decision = "new"
                match_cost = None
                observed_blocks = 1
                first_seen = current["first_time"]

            entries[pid] = {
                "persistent_id": pid,
                "descriptor": descriptor,
                "category_distribution": category,
                "last_class_probs": current["class_probs"],
                "first_seen": first_seen,
                "last_seen": current["last_time"],
                "last_box": current["last_box"],
                "last_block_id": block_id,
                "last_local_id": local_id,
                "observed_blocks": observed_blocks,
                "status": "visible",
            }
            mapping[local_id] = pid
            decisions[local_id] = {
                "decision": decision,
                "cost": match_cost,
            }

        seen = set(mapping.values())
        for pid, entry in entries.items():
            gap = float(end - entry["last_seen"])
            entry["gap_seconds"] = gap

            if pid in seen:
                continue
            if (
                entry["status"] == "archived"
                or gap > self.config.temporal_tolerance
            ):
                entry["status"] = "archived"
            else:
                entry["status"] = "missing"

        self.entries = entries
        self.next_pid = next_pid
        self.previous_block_id = block_id
        self.next_block_id = block_id + 1
        self.previous_end = end
        self.started = True

        return {
            "video_key": self.video_key,
            "block_id": block_id,
            "local_to_persistent": mapping,
            "decisions": decisions,

            # 返回可微Tensor，供后续模块和训练使用。
            "descriptors": {
                pid: entries[pid]["descriptor"].clone()
                for pid in sorted(seen)
            },
            "statuses": {
                pid: entry["status"] for pid, entry in entries.items()
            },
        }

    def detach_history(self):
        """
        仅在明确的截断反向传播边界调用。
        不要默认每个Block调用，否则无法跨块传播梯度。
        """
        self.entries = {
            pid: {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in entry.items()
            }
            for pid, entry in self.entries.items()
        }

    def snapshot(self):
        """用于保存/检查的独立CPU副本，不作为训练输入。"""
        return {
            "video_key": self.video_key,
            "video_id": self.video_id,
            "next_block_id": self.next_block_id,
            "entries": {
                pid: {
                    key: value.detach().cpu().clone()
                    if torch.is_tensor(value) else value
                    for key, value in entry.items()
                }
                for pid, entry in self.entries.items()
            },
        }