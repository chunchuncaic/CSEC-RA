from dataclasses import replace

from util.video_chunking import build_video_blocks


def build_ag_blocks(
    dataset,
    video_id,
    video_path,
    original_frames,
    duration_seconds,
    chunk_seconds=8,
):
    """
    dataset：已有 AGImageDataset 实例。
    original_frames：实际可获取的原视频帧引用。
    不允许用 dataset.get_video_indices() 代替完整原视频帧清单。
    """
    annotation_map = {}

    for dataset_idx in dataset.get_video_indices(video_id):
        metadata = dataset.get_metadata(dataset_idx)
        frame_id = metadata["frame_id"]

        if frame_id in annotation_map:
            raise ValueError(f"AG 标注中出现重复帧号：{frame_id}")

        annotation_map[frame_id] = metadata

    original_frames = tuple(original_frames)
    available_frame_ids = {
        frame.frame_id for frame in original_frames
    }

    # 若缺失某个已标注帧，先暴露问题，不静默遗漏监督。
    missing_annotations = (
        set(annotation_map) - available_frame_ids
    )
    if missing_annotations:
        raise ValueError(
            "原始帧清单缺少已有标注帧，"
            "请检查帧号基准、视频版本或数据完整性："
            f"{sorted(missing_annotations)[:10]}"
        )

    aligned_frames = []

    for frame in original_frames:
        metadata = annotation_map.get(frame.frame_id)

        aligned_frames.append(
            replace(
                frame,
                annotation_index=(
                    metadata["dataset_idx"]
                    if metadata is not None else None
                ),
                image_id=(
                    metadata["image_id"]
                    if metadata is not None else None
                ),
            )
        )

    return build_video_blocks(
        video_id=video_id,
        video_path=video_path,
        frames=aligned_frames,
        duration_seconds=duration_seconds,
        chunk_seconds=chunk_seconds,
    )