import torch


PREDICTION_KEYS = (
    "pred_logits",
    "pred_boxes",
    "pred_sidx",
    "pred_oidx",
    "pred_attn_logits",
    "pred_spatial_logits",
    "pred_contacting_logits",
)


def decode_uno_frame(predictions):
    """
    单帧UNO预测适配。

    保留原始预测，并复现原PostProcessPointerDSGG的概率计算。
    不额外增加object/pair阈值，不进行pair聚合。

    AG后处理的subject类别固定为person，是角色约定，
    不覆盖Object Classification Head的原始类别分布。
    """
    p = {
        key: predictions[key].detach().cpu().float().clone()
        for key in PREDICTION_KEYS
    }

    for key, value in p.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"{key} 包含 NaN 或 Inf")

    object_count = p["pred_logits"].shape[0]
    relation_count = p["pred_sidx"].shape[0]

    if p["pred_logits"].shape != (object_count, 38):
        raise ValueError("当前适配器只支持AG的38维object logits")
    if p["pred_boxes"].shape != (object_count, 4):
        raise ValueError("Object boxes形状错误")
    if p["pred_sidx"].shape != (relation_count, object_count):
        raise ValueError("Subject Pointer形状错误")
    if p["pred_oidx"].shape != (relation_count, object_count):
        raise ValueError("Object Pointer形状错误")

    for key, count in (
        ("pred_attn_logits", 4),
        ("pred_spatial_logits", 6),
        ("pred_contacting_logits", 17),
    ):
        if p[key].shape != (relation_count, count):
            raise ValueError(f"{key} 形状错误")

    if not (p["pred_boxes"][:, 2:] > 0).all():
        raise ValueError("检测到宽高非正的预测框")

    class_probs = p["pred_logits"].softmax(-1)

    # 与原UNO一致：完整softmax后，在非背景类别中取最大值。
    object_scores, object_labels = class_probs[:, :-1].max(-1)

    subject_pointer_probs = p["pred_sidx"].softmax(-1)
    object_pointer_probs = p["pred_oidx"].softmax(-1)

    subject_scores, subject_indices = subject_pointer_probs.max(-1)
    object_pointer_scores, object_indices = object_pointer_probs.max(-1)

    return {
        "raw": p,
        "class_probs": class_probs,
        "object_scores": object_scores,
        "object_labels": object_labels,
        "subject_indices": subject_indices,
        "object_indices": object_indices,
        "subject_pointer_scores": subject_scores,
        "object_pointer_scores": object_pointer_scores,

        # 与原UNO后处理一致：排除attention背景logit后softmax。
        "attention_probs": p["pred_attn_logits"][:, :-1].softmax(-1),
        "spatial_probs": p["pred_spatial_logits"].sigmoid(),
        "contact_probs": p["pred_contacting_logits"].sigmoid(),
    }