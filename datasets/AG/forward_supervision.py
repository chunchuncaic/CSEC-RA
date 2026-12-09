"""AG关系监督工具。未标注和未知位置不自动作为负样本。"""

import torch
from scipy.optimize import linear_sum_assignment
from collections import Counter
from fractions import Fraction



RELATION_GROUPS = {
    "attention_rel": (0, 3),
    "spatial_rel": (3, 9),
    "contact_rel": (9, 26),
}


def parse_relation_annotation(annotation, complete_groups=()):
    """
    解析一条实体标注中携带的关系标签。

    返回：
        target: [26]，原始AG全局谓词编号。
        mask: [26]，可以计算监督损失的位置。

    默认只确认显式出现的正标签，不推断负标签。
    complete_groups用于显式声明某组标注完整：
    此时该组未出现的谓词才被视为负标签。

    本函数不判断关系端点，不建立跨帧身份。
    """
    complete_groups = set(complete_groups)
    unknown = complete_groups - set(RELATION_GROUPS)
    if unknown:
        raise ValueError(f"未知关系组：{sorted(unknown)}")

    target = torch.zeros(26, dtype=torch.float32)
    mask = torch.zeros(26, dtype=torch.bool)
    present_groups = {}

    for key, (start, end) in RELATION_GROUPS.items():
        values = annotation.get(key)

        if values is None:
            if key in complete_groups:
                raise ValueError(f"{key}缺失，不能声明标注完整")
            present_groups[key] = False
            continue

        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{key}必须是列表")

        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in values
        ):
            raise ValueError(f"{key}存在非整数编号")

        if len(values) != len(set(values)):
            raise ValueError(f"{key}存在重复编号")

        if any(not start <= value < end for value in values):
            raise ValueError(f"{key}编号不在[{start}, {end})内")

        if key == "attention_rel" and len(values) > 1:
            raise ValueError("attention标注包含多个互斥类别")

        present_groups[key] = bool(values)

        if key in complete_groups:
            mask[start:end] = True

        for value in values:
            target[value] = 1.0
            mask[value] = True

    return {
        "target": target,
        "mask": mask,
        "present_groups": present_groups,
    }
def match_frame_objects(
    predictions,
    annotations,
    image_size_hw,
    iou_threshold=0.5,
):
    """
    单帧预测实体与GT的一对一匹配。

    predictions:
        [{
            "local_id": int,
            "category_id": int,
            "box": 归一化cxcywh，长度4
        }, ...]

    annotations:
        当前image_id对应的原始COCO标注列表。
        bbox采用原图像素xywh。

    image_size_hw:
        标注原图的(height, width)，不是模型输入尺寸。

    要求预测框仍与完整原图对应；不适用于未还原的裁剪框。

    返回local_id到annotation_id的帧内映射。
    annotation_id不是跨帧身份。
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU阈值必须在(0,1]")

    height, width = image_size_hw
    if (
        height <= 0 or width <= 0
        or not torch.isfinite(torch.tensor([height, width])).all()
    ):
        raise ValueError("原图尺寸无效")

    local_ids = [row["local_id"] for row in predictions]
    if len(local_ids) != len(set(local_ids)):
        raise ValueError("同帧预测local_id重复")

    annotation_ids = [row["id"] for row in annotations]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("GT annotation_id重复")

    if len({row["image_id"] for row in annotations}) > 1:
        raise ValueError("混入多个标注帧")

    # 不把crowd标注作为普通实体匹配目标。
    usable_gt = [
        row for row in annotations
        if row.get("iscrowd", 0) in (0, -1)
    ]

    def boxes_to_xyxy(rows, predicted):
        boxes = []
        for row in rows:
            value = row["box"] if predicted else row["bbox"]
            box = torch.as_tensor(value).detach().cpu().double()
            if box.shape != (4,) or not torch.isfinite(box).all():
                raise ValueError("实体框必须为有限的4维向量")
            if not (box[2:] > 0).all():
                raise ValueError("实体框宽高必须为正")

            if predicted:
                center = box[:2]
                size = box[2:]
                xyxy = torch.cat([
                    center - size / 2,
                    center + size / 2,
                ])
                xyxy *= torch.tensor(
                    [width, height, width, height],
                    dtype=torch.float64,
                )
            else:
                xyxy = torch.cat([box[:2], box[:2] + box[2:]])

            # 在同一原图边界内计算IoU。
            xyxy[0::2] = xyxy[0::2].clamp(0, width)
            xyxy[1::2] = xyxy[1::2].clamp(0, height)
            boxes.append(xyxy)

        return torch.stack(boxes) if boxes else torch.empty(
            0, 4, dtype=torch.float64
        )

    predicted_boxes = boxes_to_xyxy(predictions, True)
    gt_boxes = boxes_to_xyxy(usable_gt, False)

    result = {
        "local_to_annotation": {},
        "matched_iou": {},
        "unmatched_local_ids": list(local_ids),
        "unmatched_annotation_ids": [row["id"] for row in usable_gt],
        "ignored_annotation_ids": [
            row["id"] for row in annotations
            if row.get("iscrowd", 0) not in (0, -1)
        ],
    }
    if not predictions or not usable_gt:
        return result

    intersection_start = torch.maximum(
        predicted_boxes[:, None, :2], gt_boxes[None, :, :2]
    )
    intersection_end = torch.minimum(
        predicted_boxes[:, None, 2:], gt_boxes[None, :, 2:]
    )
    intersection = (
        intersection_end - intersection_start
    ).clamp(min=0).prod(-1)

    predicted_area = (
        predicted_boxes[:, 2:] - predicted_boxes[:, :2]
    ).clamp(min=0).prod(-1)
    gt_area = (
        gt_boxes[:, 2:] - gt_boxes[:, :2]
    ).clamp(min=0).prod(-1)

    union = predicted_area[:, None] + gt_area[None, :] - intersection
    iou = intersection / union.clamp(min=1e-12)

    category_compatible = torch.tensor([
        [
            prediction["category_id"] == annotation["category_id"]
            for annotation in usable_gt
        ]
        for prediction in predictions
    ], dtype=torch.bool)

    valid = category_compatible & (iou >= iou_threshold)
    real_cost = (1 - iou).masked_fill(~valid, float("inf"))

    # 独立dummy允许拒绝匹配。
    # 大dummy代价优先保留最多的有效匹配，
    # 再在这些匹配中选择总IoU较高的方案。
    count = len(predictions)
    dummy = torch.full(
        (count, count), float("inf"), dtype=torch.float64
    )
    dummy.fill_diagonal_(float(count + 1))
    cost = torch.cat([real_cost, dummy], dim=1).numpy()
    rows, columns = linear_sum_assignment(cost)

    mapping = {}
    matched_iou = {}
    for row, column in zip(rows, columns):
        if column >= len(usable_gt):
            continue
        local_id = predictions[row]["local_id"]
        mapping[local_id] = usable_gt[column]["id"]
        matched_iou[local_id] = float(iou[row, column])

    matched_gt = set(mapping.values())
    result.update({
        "local_to_annotation": mapping,
        "matched_iou": matched_iou,
        "unmatched_local_ids": [
            local_id for local_id in local_ids if local_id not in mapping
        ],
        "unmatched_annotation_ids": [
            row["id"] for row in usable_gt if row["id"] not in matched_gt
        ],
    })
    return result
def bind_frame_relations(candidate_pairs, annotations, frame_match):
    """
    将有方向的预测local pair绑定到当前标注帧的关系监督。

    candidate_pairs:
        [(subject_local_id, object_local_id), ...]

    annotations:
        当前帧的原始标注，保持原始顺序。
        沿用UNO约定：crowd过滤后的第一条必须是person主体。

    frame_match:
        match_frame_objects()的返回值。

    这里只建立帧内监督，不产生GT跨帧身份。
    """
    if len({row["image_id"] for row in annotations}) > 1:
        raise ValueError("关系绑定混入多个标注帧")

    retained = [
        row for row in annotations
        if row.get("iscrowd", 0) in (0, -1)
    ]

    # 不猜测主体，也不擅自重新排列GT。
    if not retained or retained[0]["category_id"] != 1:
        raise ValueError("不满足UNO的首条标注为person主体约定")

    ids = [row["id"] for row in retained]
    if len(ids) != len(set(ids)):
        raise ValueError("annotation_id重复")

    subject_id = retained[0]["id"]
    object_annotations = {
        row["id"]: row for row in retained[1:]
    }
    mapping = frame_match["local_to_annotation"]

    pairs = [tuple(pair) for pair in candidate_pairs]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("候选实体对必须包含两个端点")
    if len(pairs) != len(set(pairs)):
        raise ValueError("候选pair重复，应先按local pair去重")

    supervised = {}
    skipped = {}

    for pair in pairs:
        subject_local, object_local = pair

        if subject_local == object_local:
            skipped[pair] = "self_pair"
            continue

        if subject_local not in mapping or object_local not in mapping:
            skipped[pair] = "unmatched_endpoint"
            continue

        matched_subject = mapping[subject_local]
        matched_object = mapping[object_local]

        # 不自动翻转反方向的pair。
        if matched_subject != subject_id:
            skipped[pair] = "subject_not_ag_anchor"
            continue
        if matched_object not in object_annotations:
            skipped[pair] = "invalid_object_endpoint"
            continue

        annotation = object_annotations[matched_object]

        # 非空组沿用UNO多热标签：列出的为1，组内其他类别为0。
        # 空组或缺失组保持未知，不作为整组负监督。
        complete_groups = [
            key for key in RELATION_GROUPS
            if annotation.get(key)
        ]
        labels = parse_relation_annotation(
            annotation,
            complete_groups=complete_groups,
        )

        if not bool(labels["mask"].any()):
            skipped[pair] = "no_relation_supervision"
            continue

        supervised[pair] = {
            "target": labels["target"],
            "mask": labels["mask"],
            "subject_annotation_id": matched_subject,
            "object_annotation_id": matched_object,
            "image_id": annotation["image_id"],
            "label_layout": "AG_global_0_25",
            "direction_protocol": "original_UNO_AG",
        }

    return {
        "supervised_pairs": supervised,
        "skipped_pairs": skipped,
    }
def aggregate_block_relation_targets(frame_records):
    """
    聚合单个Block内、已映射到预测Persistent Pair的帧级监督。

    frame_records每条包含：
        image_id
        persistent_pair: (subject_pid, object_pid)
        target: [26]，二值标签
        mask: [26]，有效监督位置

    只统计mask=True的观测。
    有效观测中同时出现0和1的类别标记冲突，不计算块级损失。
    只有一个有效观测时可监督，但support_count会明确记录。
    """
    groups = {}
    seen = set()

    for record in frame_records:
        pair = tuple(record["persistent_pair"])
        if len(pair) != 2 or pair[0] == pair[1]:
            raise ValueError("持久实体对必须包含不同的两个端点")

        key = (record["image_id"], pair)
        if key in seen:
            raise ValueError("同一标注帧、同一持久pair监督重复")
        seen.add(key)

        target = torch.as_tensor(record["target"]).detach().cpu().float()
        raw_mask = torch.as_tensor(record["mask"]).detach().cpu()

        if target.shape != (26,) or raw_mask.shape != (26,):
            raise ValueError("target和mask必须为26维")
        if raw_mask.dtype != torch.bool:
            raise ValueError("mask必须为bool")
        if not torch.isfinite(target).all():
            raise ValueError("target包含NaN或Inf")
        if not ((target == 0) | (target == 1)).all():
            raise ValueError("target必须是二值标签")

        groups.setdefault(pair, []).append((target, raw_mask))

    result = {}
    for pair, rows in groups.items():
        targets = torch.stack([row[0] for row in rows])
        masks = torch.stack([row[1] for row in rows])

        support = masks.sum(dim=0)
        positive = ((targets == 1) & masks).sum(dim=0)
        negative = ((targets == 0) & masks).sum(dim=0)
        conflict = (positive > 0) & (negative > 0)

        valid = (support > 0) & ~conflict
        target = torch.zeros(26)
        target[valid & (positive > 0)] = 1

        result[pair] = {
            "target": target,
            "mask": valid,
            "conflict_mask": conflict,
            "support_count": support,
            "annotated_frame_count": len(rows),
        }

    return result
def build_block_supervision(
    graph,
    forward_result,
    images_by_id,
    annotations_by_image,
    iou_threshold=0.5,
):
    """
    构造一个视频、一个Block的关系监督。

    images_by_id:
        从当前split的images构造：{image_id: image_record}
    annotations_by_image:
        从当前split的annotations构造：{image_id: [annotations]}

    graph为并行v2的graph.pt。
    forward_result为同一Block的正序结果。
    """
    scope = (graph["dataset"], graph["split"], graph["video_name"])
    if graph.get("schema_version") != 2:
        raise ValueError("需要并行v2图")
    if forward_result.get("stage") != "forward":
        raise ValueError("输入不是正序结果")
    if tuple(forward_result["video_key"]) != scope:
        raise ValueError("视频或split不对应")

    for key in ("video_id", "block_id"):
        if graph[key] != forward_result[key]:
            raise ValueError(f"{key}不对应")

    start = Fraction(graph["start_seconds"])
    end = Fraction(graph["end_seconds"])
    if (
        Fraction(forward_result["start_seconds"]) != start
        or Fraction(forward_result["end_seconds"]) != end
    ):
        raise ValueError("Block时间区间不对应")

    mapping = forward_result["identity"]["local_to_persistent"]
    objects = {}
    local_ids = set()

    for obj in graph["objects"]:
        local_id = obj["local_id"]
        if local_id in local_ids:
            raise ValueError("局部实体ID重复")
        local_ids.add(local_id)

        for obs in obj["observations"]:
            timestamp = Fraction(obs["timestamp"])
            key = (timestamp, local_id)
            if key in objects:
                raise ValueError("同帧实体观测重复")
            objects[key] = {
                "local_id": local_id,
                "category_id": obs["category_id"],
                "box": obs["box"],
            }

    if set(mapping) != local_ids:
        raise ValueError("局部实体身份映射不完整")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("同块多个局部实体映射到同一个Persistent ID")

    pairs_by_time = {}
    for row in graph["relation_observations"]:
        timestamp = Fraction(row["timestamp"])
        pair = (row["subject_local_id"], row["object_local_id"])

        if any((timestamp, endpoint) not in objects for endpoint in pair):
            raise ValueError("关系端点缺少同帧实体观测")

        pairs_by_time.setdefault(timestamp, set()).add(pair)

    stats = Counter()
    records = []
    seen_times = set()
    seen_images = set()

    for frame in graph["frames"]:
        timestamp = Fraction(frame["timestamp"])
        if timestamp in seen_times or not start <= timestamp < end:
            raise ValueError("帧时间重复或越界")
        seen_times.add(timestamp)
        stats["available_frames"] += 1

        image_id = frame.get("image_id")
        if image_id is None:
            stats["unannotated_frames"] += 1
            continue

        if image_id in seen_images:
            raise ValueError("同一标注帧重复")
        seen_images.add(image_id)

        if image_id not in images_by_id:
            raise ValueError("缓存引用的image_id不存在于当前split")

        image = images_by_id[image_id]
        if (
            image["video_id"] != graph["video_id"]
            or image["frame_id"] != frame["frame_id"]
        ):
            raise ValueError("标注帧元数据与缓存不对应")

        annotations = annotations_by_image.get(image_id, [])
        if any(
            row["image_id"] != image_id
            or row["video_id"] != graph["video_id"]
            for row in annotations
        ):
            raise ValueError("GT混入其他帧或视频")

        stats["annotated_frames"] += 1
        if not annotations:
            stats["frames_without_gt"] += 1
            continue

        predictions = [
            prediction
            for (time, _), prediction in objects.items()
            if time == timestamp
        ]
        matched = match_frame_objects(
            predictions,
            annotations,
            (image["height"], image["width"]),
            iou_threshold=iou_threshold,
        )

        candidates = sorted(pairs_by_time.get(timestamp, set()))
        bound = bind_frame_relations(candidates, annotations, matched)

        stats["candidate_pair_frames"] += len(candidates)
        stats["matched_object_observations"] += len(
            matched["local_to_annotation"]
        )

        for reason in bound["skipped_pairs"].values():
            stats[f"skipped_{reason}"] += 1

        for pair, supervision in bound["supervised_pairs"].items():
            records.append({
                "image_id": image_id,
                "persistent_pair": (mapping[pair[0]], mapping[pair[1]]),
                "target": supervision["target"],
                "mask": supervision["mask"],
            })

    if any(time not in seen_times for time, _ in objects):
        raise ValueError("实体观测缺少帧索引")
    if not set(pairs_by_time).issubset(seen_times):
        raise ValueError("关系观测缺少帧索引")

    targets = aggregate_block_relation_targets(records)
    stats["supervised_pair_frames"] = len(records)
    stats["pairs_with_valid_targets"] = sum(
        bool(row["mask"].any()) for row in targets.values()
    )
    stats["valid_pair_predicate_targets"] = sum(
        int(row["mask"].sum()) for row in targets.values()
    )
    stats["conflicting_pair_predicates"] = sum(
        int(row["conflict_mask"].sum()) for row in targets.values()
    )

    return {
        "video_key": scope,
        "block_id": graph["block_id"],
        "pair_targets": targets,
        "stats": dict(stats),
        "identity_source": "predicted_persistent_ids",
    }