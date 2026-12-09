from dataclasses import replace

from util.video_chunking import build_video_blocks, seconds


def build_movienet_blocks(
    video_id,
    video_path,
    original_frames,
    duration_seconds,
    scene_boundaries_seconds=None,
    chunk_seconds=8,
):
    """
    输入统一使用当前视频版本的时间坐标。

    scene_boundaries_seconds：
        视频内部场景边界的位置，单位为秒。
        不是场景类别，也不是镜头编号。

    None 表示没有提供场景边界标注；
    空列表表示已提供标注，但没有内部边界。
    """
    duration = seconds(duration_seconds)

    boundaries = tuple(
        sorted(
            seconds(value)
            for value in (
                scene_boundaries_seconds
                if scene_boundaries_seconds is not None
                else ()
            )
        )
    )

    if len(set(boundaries)) != len(boundaries):
        raise ValueError("场景边界时间戳重复")

    for boundary in boundaries:
        if not 0 < boundary < duration:
            raise ValueError(
                f"场景内部边界 {boundary} 不在 (0, {duration}) 内"
            )

    blocks = build_video_blocks(
        video_id=video_id,
        video_path=video_path,
        frames=original_frames,
        duration_seconds=duration,
        chunk_seconds=chunk_seconds,
    )

    blocks = tuple(
        replace(
            block,
            scene_boundaries_seconds=tuple(
                boundary
                for boundary in boundaries
                if block.start_seconds <= boundary < block.end_seconds
            ),
        )
        for block in blocks
    )

    # 保留标注可用性，区分“没有标注”和“没有边界”。
    return {
        "blocks": blocks,
        "scene_annotations_available": (
            scene_boundaries_seconds is not None
        ),
    }