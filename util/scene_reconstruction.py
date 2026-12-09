"""倒序重构控制流程。离散切分用于推理，不声称端到端可微。"""

from dataclasses import dataclass

import torch
from torch import nn

from models.temporal.backward_context import BackwardContextEncoder
from models.temporal.scene_boundary import (
    SceneBoundaryHeads,
    select_peaks,
)


@dataclass
class ReconstructionConfig:
    coarse_clean_threshold: float = 0.25
    boundary_threshold: float = 0.65
    min_boundary_gap_seconds: float = 0.25
    subscene_threshold: float = 0.70
    subscene_support: int = 2
    min_subscene_seconds: float = 2.0

    def __post_init__(self):
        if not 0 <= self.coarse_clean_threshold < self.boundary_threshold <= 1:
            raise ValueError("边界阈值配置错误")
        if not 0 <= self.subscene_threshold <= 1:
            raise ValueError("子场景阈值错误")
        if self.min_boundary_gap_seconds < 0:
            raise ValueError("边界距离不能为负")
        if self.subscene_support < 2 or self.min_subscene_seconds <= 0:
            raise ValueError("子场景需至少两个连续支持位置和正最小时长")


def sustained_cuts(candidates, start, end, config):
    """
    candidates=(block_interface_index, timestamp, score)。
    每段连续高分只生成一个子场景候选，避免逐谓词变化强制切分。
    """
    rows = [
        row for row in sorted(candidates)
        if start < row[1] < end
    ]
    runs = []
    run = []

    for row in rows:
        if row[2] < config.subscene_threshold:
            if run:
                runs.append(run)
            run = []
            continue

        if run and row[0] != run[-1][0] + 1:
            runs.append(run)
            run = []
        run.append(row)

    if run:
        runs.append(run)

    cuts = []
    previous = start
    for run in runs:
        if len(run) < config.subscene_support:
            continue
        timestamp = run[0][1]
        if (
            float(timestamp - previous) >= config.min_subscene_seconds
            and float(end - timestamp) >= config.min_subscene_seconds
        ):
            cuts.append(timestamp)
            previous = timestamp

    return cuts


def interval_references(blocks, start, end):
    """只建立来源引用，不把块级预测伪装成片段级预测。"""
    block_ids = []
    entity_observations = []
    relation_refs = []

    for block in blocks:
        if block["end"] <= start or block["start"] >= end:
            continue
        block_ids.append(block["block_id"])

        entity_observations.extend([
            row for row in block["entity_refs"]
            if start <= _fraction(row["timestamp"]) < end
        ])

        for pair, relation in (
            block["forward_result"]["observed_relations"].items()
        ):
            timestamps = relation["evidence_timestamps"]
            sources = relation["source_observations"]
            if len(timestamps) != len(sources):
                raise ValueError("关系来源与时间戳数量不一致")

            selected = [
                {"timestamp": timestamp, "observation_id": list(source)}
                for timestamp, source in zip(timestamps, sources)
                if start <= _fraction(timestamp) < end
            ]
            if selected:
                relation_refs.append({
                    "block_id": block["block_id"],
                    "persistent_pair": list(pair),
                    "episode": relation["episode"],
                    "prediction_scope": "whole_block_context",
                    "evidence_in_interval": selected,
                })

    return {
        "block_ids": block_ids,
        "persistent_ids": sorted({
            row["persistent_id"] for row in entity_observations
        }),
        "entity_observations": entity_observations,
        "relation_refs": relation_refs,
    }


def _fraction(value):
    from fractions import Fraction
    return Fraction(value)


def build_hierarchy(blocks, boundaries, subscene_candidates, config):
    start = blocks[0]["start"]
    end = blocks[-1]["end"]
    cuts = sorted({
        _fraction(row["timestamp"])
        for row in boundaries
        if start < _fraction(row["timestamp"]) < end
    })
    edges = [start] + cuts + [end]
    scenes = []

    for scene_id, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        subcuts = sustained_cuts(subscene_candidates, a, b, config)
        subedges = [a] + subcuts + [b]

        children = []
        for sub_id, (sa, sb) in enumerate(
            zip(subedges[:-1], subedges[1:])
        ):
            children.append({
                "subscene_id": sub_id,
                "start_seconds": str(sa),
                "end_seconds": str(sb),
                **interval_references(blocks, sa, sb),
            })

        scenes.append({
            "scene_id": scene_id,
            "start_seconds": str(a),
            "end_seconds": str(b),
            "subscene_partitioned": bool(subcuts),
            "subscenes": children,
            **interval_references(blocks, a, b),
        })

    return {
        "interval_convention": "[start,end)",
        "relation_prediction_scope": "block_level_references",
        "subscene_policy": "consecutive_block_interface_support",
        "scenes": scenes,
    }


class BackwardStage(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ReconstructionConfig()
        self.context = BackwardContextEncoder()
        self.heads = SceneBoundaryHeads()

    def forward(self, blocks):
        if not blocks:
            raise ValueError("倒序输入不能为空")

        contexts = self.context(blocks)
        boundaries = []
        diagnostics = []
        prototype_updates = []
        subscene_candidates = []

        prototype = None
        prototype_weight = 0
        config = self.config

        for index in range(len(blocks) - 1, -1, -1):
            block = blocks[index]
            context = contexts[index]
            interface_score = None

            if index + 1 < len(blocks):
                right = blocks[index + 1]
                value = self.heads.interface(
                    block, right, context, contexts[index + 1]
                )
                interface_score = None if value is None else float(value)

                if (
                    interface_score is not None
                    and interface_score >= config.boundary_threshold
                ):
                    boundaries.append({
                        "kind": "block_interface",
                        "timestamp": str(block["end"]),
                        "score": interface_score,
                        "evidence_interval": [
                            str(block["times"][-1]),
                            str(right["times"][0]),
                        ],
                    })

                # 不确定或已判定切换时，均停止沿用右侧原型。
                # 不确定不等于已经接受场景边界。
                if (
                    interface_score is None
                    or interface_score >= config.coarse_clean_threshold
                ):
                    prototype = None
                    prototype_weight = 0

                subscene_candidates.append((
                    index,
                    block["end"],
                    float(self.heads.subscene(
                        context, contexts[index + 1]
                    )),
                ))

            coarse = float(self.heads.coarse(block, context, prototype))
            refine = coarse >= config.coarse_clean_threshold
            fine_scores = []
            internal_cuts = []

            if refine:
                scores = self.heads.fine(block, context)
                fine_scores = scores.detach().cpu().tolist()
                candidate_times = block["times"][1:]

                peak_indices = select_peaks(
                    candidate_times,
                    fine_scores,
                    config.boundary_threshold,
                    config.min_boundary_gap_seconds,
                )

                for peak in peak_indices:
                    timestamp = candidate_times[peak]
                    internal_cuts.append(timestamp)
                    boundaries.append({
                        "kind": "within_block",
                        "block_id": index,
                        "timestamp": str(timestamp),
                        "score": fine_scores[peak],
                        "evidence_interval": [
                            str(block["times"][peak]),
                            str(timestamp),
                        ],
                    })

            resolved = bool(internal_cuts)
            clean = not refine
            edges = [block["start"]] + sorted(internal_cuts) + [block["end"]]

            if clean or resolved:
                # 从右向左处理时间一致的片段。
                segments = list(zip(edges[:-1], edges[1:]))
                for a, b in reversed(segments):
                    candidate, weight = self.heads.segment_prototype(
                        block, context, a, b
                    )
                    if candidate is not None:
                        if prototype is None:
                            prototype = candidate
                            prototype_weight = weight
                        else:
                            total = prototype_weight + weight
                            prototype = (
                                prototype * prototype_weight
                                + candidate * weight
                            ) / total
                            prototype_weight = total

                        prototype_updates.append({
                            "block_id": index,
                            "start_seconds": str(a),
                            "end_seconds": str(b),
                            "frame_count": weight,
                            "mode": (
                                "refined_portion" if resolved
                                else "clean_block"
                            ),
                        })

                    # 下一段属于边界左侧的新候选场景。
                    if a != block["start"]:
                        prototype = None
                        prototype_weight = 0
            else:
                # 可疑但无法定位：不以整块污染原型。
                prototype = None
                prototype_weight = 0

            diagnostics.append({
                "block_id": index,
                "coarse_score": coarse,
                "interface_to_next_score": interface_score,
                "refined": refine,
                "fine_scores": fine_scores,
                "fine_timestamps": [
                    str(x) for x in block["times"][1:]
                ] if refine else [],
                "prototype_update_deferred": not (clean or resolved),
            })

        boundaries.sort(key=lambda row: _fraction(row["timestamp"]))
        diagnostics.sort(key=lambda row: row["block_id"])

        return {
            "schema_version": 1,
            "stage": "backward",
            "video_key": blocks[0]["forward_result"]["video_key"],
            "contexts": contexts,
            "boundaries": boundaries,
            "block_diagnostics": diagnostics,
            "prototype_updates": prototype_updates,
            "hierarchy": build_hierarchy(
                blocks, boundaries, subscene_candidates, config
            ),
        }