
from copy import deepcopy
from dataclasses import asdict, dataclass
from fractions import Fraction

import torch
import torch.nn.functional as F

from util.uno_prediction_adapter import decode_uno_frame


@dataclass
class ParallelConfig:
    # 这些阈值只用于块内轨迹关联，不过滤原始关系预测。
    association_iou: float = 0.1
    association_cosine: float = 0.5
    max_gap_seconds: float = 0.5


def box_iou_one(a, b):
    """两个归一化cxcywh框的IoU。"""
    a0, a1 = a[:2] - a[2:] / 2, a[:2] + a[2:] / 2
    b0, b1 = b[:2] - b[2:] / 2, b[:2] + b[2:] / 2

    intersection = (
        torch.minimum(a1, b1) - torch.maximum(a0, b0)
    ).clamp(min=0).prod()

    area_a = a[2:].clamp(min=0).prod()
    area_b = b[2:].clamp(min=0).prod()

    return intersection / (
        area_a + area_b - intersection
    ).clamp(min=1e-8)


class BlockLocalGraph:
    """
    并行阶段v2：
    - 一个实例只处理一个Block；
    - 保留Pointer实际引用的实体观测；
    - 保留全部Relation Slot记录；
    - 不做持久身份匹配；
    - 不生成正序阶段的融合关系表示x。
    """

    def __init__(self, config=None):
        self.config = config or ParallelConfig()
        self.tracks = {}
        self.pairs = set()
        self.relation_observations = []
        self.frame_count = 0
        self.last_time = None
        self.last_decode_index = None

    def update(self, timestamp, decode_index, predictions, features):
        timestamp = Fraction(str(timestamp))
        time = float(timestamp)

        if self.last_time is not None and timestamp <= self.last_time:
            raise ValueError("Block内时间戳必须严格递增")
        if (
            self.last_decode_index is not None
            and decode_index <= self.last_decode_index
        ):
            raise ValueError("解码位置必须严格递增")

        decoded = decode_uno_frame(predictions)
        p = decoded["raw"]

        slots = features["object_slots"].detach().cpu().float()
        relation_slots = features["relation_slots"].detach().cpu().float()

        if slots.shape != (p["pred_logits"].shape[0], 512):
            raise ValueError("Object Slots形状错误")
        if relation_slots.shape != (p["pred_sidx"].shape[0], 512):
            raise ValueError("Relation Slots形状错误")
        if not torch.isfinite(slots).all():
            raise ValueError("Object Slots包含NaN或Inf")
        if not torch.isfinite(relation_slots).all():
            raise ValueError("Relation Slots包含NaN或Inf")

        boxes = p["pred_boxes"]
        labels = decoded["object_labels"]
        scores = decoded["object_scores"]
        subject_indices = decoded["subject_indices"]
        object_indices = decoded["object_indices"]

        # 原UNO场景图由Pointer选择端点。
        # 去重仅用于实体观测，不能删除重复pair的Relation Slots。
        referenced_slots = sorted(set(
            subject_indices.tolist() + object_indices.tolist()
        ))

        edges = []
        for slot in referenced_slots:
            for local_id, track in self.tracks.items():
                previous = track["observations"][-1]
                gap = time - previous["time_seconds"]

                if not 0 < gap <= self.config.max_gap_seconds:
                    continue
                if int(labels[slot]) != track["category_id"]:
                    continue

                overlap = float(box_iou_one(
                    boxes[slot], previous["box"]
                ))
                cosine = float(F.cosine_similarity(
                    slots[slot], previous["appearance"], dim=0
                ))

                if (
                    overlap >= self.config.association_iou
                    and cosine >= self.config.association_cosine
                ):
                    edges.append((
                        0.5 * overlap + 0.5 * cosine,
                        slot,
                        local_id,
                    ))

        edges.sort(key=lambda row: (-row[0], row[1], row[2]))
        assignment = {}
        used_tracks = set()

        for _, slot, local_id in edges:
            if slot not in assignment and local_id not in used_tracks:
                assignment[slot] = local_id
                used_tracks.add(local_id)

        for slot in referenced_slots:
            if slot not in assignment:
                local_id = len(self.tracks)
                self.tracks[local_id] = {
                    "local_id": local_id,
                    "category_id": int(labels[slot]),
                    "observations": [],
                }
                assignment[slot] = local_id

        for slot in referenced_slots:
            local_id = assignment[slot]
            track = self.tracks[local_id]
            history = track["observations"]

            previous_timestamp = None
            previous_box = None
            displacement = None
            motion_dt = None
            motion_valid = False

            if history:
                previous = history[-1]
                motion_dt = time - previous["time_seconds"]
                if 0 < motion_dt <= self.config.max_gap_seconds:
                    previous_timestamp = previous["timestamp"]
                    previous_box = previous["box"].clone()
                    displacement = boxes[slot] - previous_box
                    motion_valid = True

            observation = {
                "decode_index": int(decode_index),
                "timestamp": str(timestamp),
                "time_seconds": time,
                "slot_id": slot,
                "box": boxes[slot].clone(),
                "score": float(scores[slot]),
                "category_id": int(labels[slot]),
                "class_probs": decoded["class_probs"][slot].clone(),
                "class_logits": p["pred_logits"][slot].clone(),
                "appearance": slots[slot].clone(),

                # 保存原始位移与区间；正序阶段再计算相对运动。
                "previous_timestamp": previous_timestamp,
                "previous_box": previous_box,
                "displacement": displacement,
                "motion_dt": motion_dt,
                "motion_valid": motion_valid,
            }
            history.append(observation)
            track["category_id"] = int(labels[slot])

        for query in range(relation_slots.shape[0]):
            subject_slot = int(subject_indices[query])
            object_slot = int(object_indices[query])
            subject_local = assignment[subject_slot]
            object_local = assignment[object_slot]

            subject_pointer_score = float(
                decoded["subject_pointer_scores"][query]
            )
            object_pointer_score = float(
                decoded["object_pointer_scores"][query]
            )

            record = {
                # frame + query联合唯一，query编号会在下一帧复用。
                "observation_id": (int(decode_index), query),
                "decode_index": int(decode_index),
                "timestamp": str(timestamp),
                "relation_slot_id": query,

                "subject_slot_id": subject_slot,
                "object_slot_id": object_slot,
                "subject_local_id": subject_local,
                "object_local_id": object_local,

                "subject_pointer_score": subject_pointer_score,
                "object_pointer_score": object_pointer_score,
                "pointer_score": (
                    subject_pointer_score * object_pointer_score
                ),

                "relation_slot": relation_slots[query].clone(),
                "attention_logits": p["pred_attn_logits"][query].clone(),
                "spatial_logits": p["pred_spatial_logits"][query].clone(),
                "contact_logits": p["pred_contacting_logits"][query].clone(),
                "attention_prob": decoded["attention_probs"][query].clone(),
                "spatial_prob": decoded["spatial_probs"][query].clone(),
                "contact_prob": decoded["contact_probs"][query].clone(),

                # 原UNO AG后处理的角色与分数约定。
                "uno_subject_label": 1,
                "uno_subject_score": 1.0,
                "uno_object_label": int(labels[object_slot]),
                "uno_object_score": float(scores[object_slot]),

                # 原始证据仍保留，供后续明确处理。
                "is_self_pair": subject_local == object_local,
            }

            self.relation_observations.append(record)
            if subject_local != object_local:
                self.pairs.add((subject_local, object_local))

        self.frame_count += 1
        self.last_time = timestamp
        self.last_decode_index = int(decode_index)
        return dict(assignment)

    def export(self):
        return deepcopy({
            "schema_version": 2,
            "config": asdict(self.config),
            "frame_count": self.frame_count,
            "objects": list(self.tracks.values()),
            "candidate_pairs": [
                {
                    "subject_local_id": subject,
                    "object_local_id": obj,
                }
                for subject, obj in sorted(self.pairs)
            ],
            "relation_observations": self.relation_observations,
            "box_format": "normalized_cxcywh",
            "motion_format": "raw_box_displacement_with_interval",
            "prediction_protocol": "uno_ag_pointer",
            "association": "block_local_class_iou_cosine_greedy",
            "relation_convention": {
                "pointer_pair": "subject_to_object",
                "attention": "subject_to_object",
                "contact": "subject_to_object",
                "spatial": "object_to_subject",
            },
        })