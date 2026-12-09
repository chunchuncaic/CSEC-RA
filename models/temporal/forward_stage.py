from fractions import Fraction

import torch
from torch import nn

from util.object_memory import ObjectMemory
from models.temporal.pair_evidence import PairEvidenceEncoder
from models.temporal.state_aware_relation import StateAwareRelationCell


def cpu_snapshot(value):
    """只在保存结果时使用；不用于内部记忆更新。"""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    return value


class ForwardStage(nn.Module):
    def __init__(self, video_key, video_id, relation_tolerance=30.0,
                 peak_weight=0.0):
        super().__init__()
        if relation_tolerance <= 0:
            raise ValueError("relation_tolerance必须为正")

        self.video_key = video_key
        self.video_id = video_id
        self.relation_tolerance = relation_tolerance

        # --- M3: weight of the peak-preserving evidence channel ---
        # Kept as a plain float (not a Parameter) so that it never enters
        # state_dict; existing checkpoints keep loading with strict=True
        # regardless of the value used at train or test time.
        # 0.0 == exact legacy behaviour.
        if peak_weight < 0:
            raise ValueError("peak_weight不能为负")
        self.peak_weight = float(peak_weight)

        self.objects = ObjectMemory(video_key, video_id)
        self.evidence_encoder = PairEvidenceEncoder()
        self.relation_cell = StateAwareRelationCell()

        self.relations = {}
        self.archives = []

    def forward(self, graph):
        if graph.get("schema_version") != 2:
            raise ValueError("正序阶段只接受并行v2图")
        if graph.get("relation_convention", {}).get("spatial") != (
            "object_to_subject"
        ):
            raise ValueError("缺少或不支持当前AG关系方向约定")

        identity = self.objects.update(graph)
        evidence = self.evidence_encoder(
            graph,
            identity["local_to_persistent"],
            persistent_descriptors=identity["descriptors"],
        )

        # 从旧字典读取，创建新记录；不原地覆盖旧Tensor。
        previous = self.relations
        updated = {key: dict(value) for key, value in previous.items()}
        end = Fraction(graph["end_seconds"])
        observed_results = {}
        lifecycle = {}

        for pair, row in evidence.items():
            old = previous.get(pair)
            gap = None
            if old is not None:
                gap = float(row["first_seen"] - old["last_seen"])

            reusable = (
                old is not None
                and old["status"] != "archived"
                and gap is not None
                and 0 < gap <= self.relation_tolerance
            )

            x = row["x"].unsqueeze(0)
            if reusable:
                result = self.relation_cell(
                    x,
                    old["m"].unsqueeze(0),
                    old["q"].unsqueeze(0),
                    row["eta"].unsqueeze(0),
                )
                event = (
                    "reappeared" if old["status"] == "missing"
                    else "matched"
                )
                episode = old["episode"]
                dynamics = {
                    "valid": True,
                    "delta_m": result["m"][0] - old["m"],
                    "delta_q": result["q"][0] - old["q"],
                    "delta_probs": (
                        result["probabilities"][0] - old["probabilities"]
                    ),
                    "gap_seconds": gap,
                }
            else:
                if old is not None and old["status"] != "archived":
                    self.archives.append(cpu_snapshot({
                        "pair": pair,
                        "reason": "temporal_timeout",
                        **old,
                    }))

                result = self.relation_cell.initialize(x)
                event = "new" if old is None else "reinitialized"
                episode = 0 if old is None else old["episode"] + 1

                # 没有可比较历史，不伪造零变化。
                dynamics = {
                    "valid": False,
                    "delta_m": None,
                    "delta_q": None,
                    "delta_probs": None,
                    "gap_seconds": None,
                }

            # --- M2 / M3 fusion ---
            # M2 (prior logit adjustment) is applied inside the relation cell,
            # so `result["logits"]` is already corrected. M3 adds the
            # peak-preserving channel from PairEvidenceEncoder on top.
            # The SAME corrected logits feed the reported prediction, the
            # stored probabilities and therefore the next-step memory state,
            # so training / evaluation / recurrence never disagree.
            logits = result["logits"][0]
            peak = row.get("peak_logit")
            if peak is not None and self.peak_weight:
                logits = logits + self.peak_weight * peak
            probabilities = logits.sigmoid()
            if dynamics["valid"]:
                dynamics["delta_probs"] = probabilities - old["probabilities"]

            state = result["state_probs"]
            updated[pair] = {
                "m": result["m"][0],
                "q": result["q"][0],
                "probabilities": probabilities,
                "last_seen": row["last_seen"],
                "last_block_id": graph["block_id"],
                "status": "observed",
                "episode": episode,
            }

            observed_results[pair] = {
                **updated[pair],
                "logits": logits,
                "state_probs": None if state is None else state[0],
                "state_valid": state is not None,
                "dynamics": dynamics,
                "auxiliary_probs": row["auxiliary_probs"],
                "evidence_timestamps": row["timestamps"],
                "source_observations": row["sources"],
                "motion_valid_mass": row["motion_valid_mass"],
            }
            lifecycle[pair] = event

        for pair, entry in updated.items():
            if pair in evidence:
                continue

            if entry["status"] == "archived":
                lifecycle[pair] = "archived"
                continue

            missing_seconds = float(end - entry["last_seen"])
            if missing_seconds > self.relation_tolerance:
                self.archives.append(cpu_snapshot({
                    "pair": pair,
                    "reason": "temporal_timeout",
                    **entry,
                }))
                entry["status"] = "archived"
                lifecycle[pair] = "archived"
            else:
                entry["status"] = "missing"
                lifecycle[pair] = "missing"

            # 没有观测：不调用State Predictor、不衰减类别记忆。
            entry["missing_seconds"] = missing_seconds

        self.relations = updated

        return {
            "schema_version": 1,
            "stage": "forward",
            "video_key": self.video_key,
            "video_id": self.video_id,
            "block_id": graph["block_id"],
            "start_seconds": graph["start_seconds"],
            "end_seconds": graph["end_seconds"],
            "identity": identity,
            "observed_relations": observed_results,
            "pair_lifecycle": lifecycle,
            "relation_convention": graph["relation_convention"],
        }

    def detach_history(self):
        """仅在显式的截断反向传播边界使用。"""
        self.objects.detach_history()
        self.relations = {
            pair: {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in entry.items()
            }
            for pair, entry in self.relations.items()
        }