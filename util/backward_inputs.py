"""读取现有并行v2缓存和正序v1结果，不运行Backbone。"""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pt(path):
    # 仅用于读取本项目自行生成、可信的缓存。
    return torch.load(path, map_location="cpu")


def checked_tensor(value, shape, name):
    value = torch.as_tensor(value).float()
    if tuple(value.shape) != tuple(shape):
        raise ValueError(f"{name}形状错误：{tuple(value.shape)}")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name}含NaN或Inf")
    return value


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if path != root and root not in path.parents:
        raise ValueError("清单中的路径越出输入目录")
    return path


def load_backward_inputs(parallel_dir, forward_dir, visual_dim=1024):
    parallel_dir = Path(parallel_dir)
    forward_dir = Path(forward_dir)

    parallel_manifest = parallel_dir / "manifest.json"
    forward_manifest = forward_dir / "manifest.json"

    pm = json.loads(parallel_manifest.read_text(encoding="utf-8"))
    fm = json.loads(forward_manifest.read_text(encoding="utf-8"))

    if pm.get("schema_version") != 2 or pm.get("status") != "complete":
        raise ValueError("需要完整的并行v2缓存")
    if (
        fm.get("schema_version") != 1
        or fm.get("stage") != "forward"
        or fm.get("status") != "complete"
    ):
        raise ValueError("需要完整的正序v1结果")

    if fm["source_manifest_sha256"] != sha256_file(parallel_manifest):
        raise ValueError("正序结果与当前并行清单不对应")

    video_key = (pm["dataset"], pm["split"], pm["video_name"])
    if tuple(fm["video_key"]) != video_key:
        raise ValueError("并行和正序结果属于不同视频")

    if len(pm["blocks"]) != len(fm["blocks"]) or not pm["blocks"]:
        raise ValueError("Block数量不同或输入为空")

    blocks = []
    previous_end = Fraction(0)
    previous_time = None
    previous_decode = None

    for block_id, (pitem, fitem) in enumerate(
        zip(pm["blocks"], fm["blocks"])
    ):
        if pitem["block_id"] != block_id or fitem["block_id"] != block_id:
            raise ValueError("Block必须从0开始按顺序排列")

        block_dir = inside(parallel_dir, pitem["directory"])
        graph = load_pt(block_dir / "graph.pt")
        forward = load_pt(inside(forward_dir, fitem["file"]))

        if graph.get("schema_version") != 2:
            raise ValueError("graph不是并行v2格式")
        if (
            tuple(forward["video_key"]) != video_key
            or forward["video_id"] != pm["video_id"]
            or graph["video_id"] != pm["video_id"]
            or graph["block_id"] != block_id
            or forward["block_id"] != block_id
        ):
            raise ValueError("Block身份信息不一致")

        if (
            graph["dataset"], graph["split"], graph["video_name"]
        ) != video_key:
            raise ValueError("graph属于其他视频")

        start = Fraction(graph["start_seconds"])
        end = Fraction(graph["end_seconds"])
        if start != previous_end or end <= start:
            raise ValueError("Block时间区间不连续或无效")
        if (
            Fraction(forward["start_seconds"]) != start
            or Fraction(forward["end_seconds"]) != end
        ):
            raise ValueError("并行和正序时间区间不一致")
        previous_end = end

        mapping = forward["identity"]["local_to_persistent"]
        local_ids = [obj["local_id"] for obj in graph["objects"]]
        if len(local_ids) != len(set(local_ids)):
            raise ValueError("局部实体ID重复")
        if set(mapping) != set(local_ids):
            raise ValueError("局部实体与Persistent ID映射不完整")

        observations = {}
        entity_refs = []
        for obj in graph["objects"]:
            local_id = obj["local_id"]
            seen_times = set()

            for obs in obj["observations"]:
                timestamp = Fraction(obs["timestamp"])
                if not start <= timestamp < end:
                    raise ValueError("实体观测位于Block之外")
                if timestamp in seen_times:
                    raise ValueError("同一实体具有重复时间观测")
                seen_times.add(timestamp)

                observations.setdefault(timestamp, []).append(obs)
                entity_refs.append({
                    "persistent_id": int(mapping[local_id]),
                    "local_id": int(local_id),
                    "block_id": block_id,
                    "timestamp": str(timestamp),
                })

        times = []
        visuals = []
        locals_at_time = []
        decode_indices = []

        for record in graph["frames"]:
            frame = load_pt(inside(block_dir, record["file"]))
            timestamp = Fraction(record["timestamp"])
            decode_index = int(record["decode_index"])

            if (
                frame.get("schema_version") != 2
                or frame["video_id"] != pm["video_id"]
                or frame["block_id"] != block_id
                or Fraction(frame["timestamp"]) != timestamp
                or frame["decode_index"] != decode_index
            ):
                raise ValueError("帧缓存和索引不一致")

            if not start <= timestamp < end:
                raise ValueError("帧时间戳位于Block之外")
            if previous_time is not None and timestamp <= previous_time:
                raise ValueError("帧时间戳重复或倒序")
            if previous_decode is not None and decode_index <= previous_decode:
                raise ValueError("原始帧索引重复或倒序")

            previous_time = timestamp
            previous_decode = decode_index

            storage = pm.get("visual_storage", "patches_v1")
            if storage == "spatial_mean_v1":
                if frame.get("visual_storage") != storage or "visual_features" in frame:
                    raise ValueError("紧凑缓存标记不一致")
                visual = checked_tensor(frame["visual_features_pooled"], (visual_dim,), "pooled visual")
                if torch.as_tensor(frame["visual_features_pooled"]).dtype != torch.float32:
                    raise ValueError("紧凑视觉缓存必须是float32")
                visuals.append(visual)
            elif storage == "patches_v1":
                if frame.get("visual_storage", "patches_v1") != "patches_v1":
                    raise ValueError("完整缓存标记不一致")
                visual = torch.as_tensor(frame["visual_features"]).float()
                if (
                    visual.ndim != 2
                    or visual.shape[0] == 0
                    or visual.shape[1] != visual_dim
                    or not torch.isfinite(visual).all()
                ):
                    raise ValueError("视觉缓存维度或数值错误")
                # 与旧入口完全相同：先恢复float32，再空间平均。
                visuals.append(visual.mean(dim=0))
            else:
                raise ValueError("未知视觉存储格式")
            times.append(timestamp)
            decode_indices.append(decode_index)

            rows = observations.get(timestamp, [])
            if rows:
                appearance = torch.stack([
                    checked_tensor(x["appearance"], (512,), "appearance")
                    for x in rows
                ]).mean(0)
                boxes = torch.stack([
                    checked_tensor(x["box"], (4,), "box")
                    for x in rows
                ]).mean(0)
                classes = torch.stack([
                    checked_tensor(x["class_probs"], (38,), "class_probs")
                    for x in rows
                ]).mean(0)

                local = torch.cat([
                    appearance, boxes, classes,
                    torch.tensor([float(len(rows))]).log1p(),
                ])
            else:
                # 555 = 外观512 + 框4 + 类别38 + 数量1。
                local = torch.zeros(555)

            locals_at_time.append(local)

        if not set(observations).issubset(set(times)):
            raise ValueError("实体观测缺少对应的帧缓存")

        if len(times) != pitem["frame_count"]:
            raise ValueError("帧数量与并行清单不符")

        descriptors = forward["identity"]["descriptors"]
        if set(descriptors) != set(mapping.values()):
            raise ValueError("持久实体描述与当前身份映射不一致")

        object_summary = (
            torch.stack([
                checked_tensor(value, (512,), "persistent descriptor")
                for value in descriptors.values()
            ]).mean(0)
            if descriptors else torch.zeros(512)
        )

        visual_matrix = (
            torch.stack(visuals)
            if visuals else torch.empty(0, visual_dim)
        )
        local_matrix = (
            torch.stack(locals_at_time)
            if locals_at_time else torch.empty(0, 555)
        )

        relation_evidence = []
        available_times = set(times)
        seen_relation_ids = set()

        for row in graph["relation_observations"]:
            timestamp = Fraction(row["timestamp"])
            source_id = tuple(row["observation_id"])

            if source_id in seen_relation_ids:
                raise ValueError("重复的关系观测")
            seen_relation_ids.add(source_id)

            if timestamp not in available_times:
                raise ValueError("关系观测缺少对应帧")

            a = row["subject_local_id"]
            b = row["object_local_id"]
            if a not in mapping or b not in mapping:
                raise ValueError("关系端点缺少持久身份")

            if mapping[a] == mapping[b]:
                continue

            slot = checked_tensor(
                row["relation_slot"], (512,), "relation_slot"
            )
            probabilities = torch.cat([
                checked_tensor(row["attention_prob"], (3,), "attention"),
                checked_tensor(row["spatial_prob"], (6,), "spatial"),
                checked_tensor(row["contact_prob"], (17,), "contact"),
            ])
            if not (
                (probabilities >= 0) & (probabilities <= 1)
            ).all():
                raise ValueError("关系概率超出范围")

            relation_evidence.append({
                "timestamp": timestamp,
                "persistent_pair": (mapping[a], mapping[b]),
                "source_id": source_id,
                "features": torch.cat([slot, probabilities]),
            })


        blocks.append({
            "block_id": block_id,
            "start": start,
            "end": end,
            "times": times,
            "decode_indices": decode_indices,
            "visuals": visual_matrix,
            "local_features": local_matrix,
            "visual_summary": (
                visual_matrix.mean(0)
                if times else torch.zeros(visual_dim)
            ),
            "visual_valid": bool(times),
            "object_summary": object_summary,
            "object_valid": bool(descriptors),
            "entity_refs": entity_refs,
            "relation_evidence": relation_evidence,
            "forward_result": forward,
        })

    if previous_end != Fraction(pm["duration"]):
        raise ValueError("末块结束时间与视频时长不一致")

    return blocks, {
        "video_key": video_key,
        "video_id": pm["video_id"],
        "duration": str(previous_end),
        "parallel_manifest_sha256": sha256_file(parallel_manifest),
        "forward_manifest_sha256": sha256_file(forward_manifest),
        "forward_debug_untrained": bool(fm.get("debug_untrained", False)),
    }
