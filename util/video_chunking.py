from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Optional, Tuple, Union


VideoID = Union[int, str]


def seconds(value):
    """转换为精确时间；FPS 可传入 '30000/1001'。"""
    if isinstance(value, bool):
        raise ValueError("时间或 FPS 不能是 bool")

    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"无效时间或 FPS：{value!r}")


def check_video_id(video_id):
    if (
        isinstance(video_id, bool)
        or not isinstance(video_id, (int, str))
        or (isinstance(video_id, str) and not video_id.strip())
    ):
        raise ValueError(f"无效 video_id：{video_id!r}")


@dataclass(frozen=True)
class FrameRef:
    # 原始帧标识，不是有效标注帧的 temporal_index。
    frame_id: int
    timestamp_seconds: Fraction

    # 原视频解码位置；关键帧图片可不提供。
    decode_index: Optional[int] = None
    image_path: Optional[str] = None

    # None 表示没有对应监督，不能当作负样本。
    annotation_index: Optional[int] = None
    image_id: Optional[int] = None


@dataclass(frozen=True)
class VideoBlock:
    video_id: VideoID
    video_path: str
    block_id: int
    start_seconds: Fraction
    end_seconds: Fraction
    frames: Tuple[FrameRef, ...]

    # MovieNet 适配器可填入，核心不使用边界来改变切块。
    scene_boundaries_seconds: Tuple[Fraction, ...] = ()


def make_cfr_frame_refs(frame_count, fps, first_frame_id):
    """
    为恒定帧率视频建立完整帧引用。

    调用方必须确认：
    1. frame_count 来自实际视频；
    2. fps 对应该视频版本；
    3. first_frame_id 与标注帧号约定一致；
    4. 视频文件实际可解码。
    """
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count <= 0
    ):
        raise ValueError("frame_count 必须是正整数")

    if (
        isinstance(first_frame_id, bool)
        or not isinstance(first_frame_id, int)
        or first_frame_id < 0
    ):
        raise ValueError("first_frame_id 必须是非负整数")

    fps = seconds(fps)
    if fps <= 0:
        raise ValueError("fps 必须大于 0")

    frames = tuple(
        FrameRef(
            frame_id=first_frame_id + i,
            timestamp_seconds=Fraction(i, 1) / fps,
            decode_index=i,
        )
        for i in range(frame_count)
    )

    # 恒定帧率视频最后一帧覆盖的时间也计入视频长度。
    duration_seconds = Fraction(frame_count, 1) / fps
    return frames, duration_seconds


def build_video_blocks(
    video_id,
    video_path,
    frames,
    duration_seconds,
    chunk_seconds=8,
):
    """
    按时间划分连续、不重叠的块。

    保留全部输入帧，不抽帧。
    输入帧可以乱序；输出按真实时间排列。
    即使某区间没有可用帧，也保留空块，保持时间区间连续。
    """
    check_video_id(video_id)

    if not isinstance(video_path, str) or not video_path.strip():
        raise ValueError("必须提供明确的视频路径")

    duration = seconds(duration_seconds)
    chunk = seconds(chunk_seconds)

    if duration <= 0 or chunk <= 0:
        raise ValueError("视频时长和块时长必须大于 0")

    ordered_frames = []
    seen_frame_ids = set()

    for frame in frames:
        if (
            isinstance(frame.frame_id, bool)
            or not isinstance(frame.frame_id, int)
            or frame.frame_id < 0
        ):
            raise ValueError(f"无效 frame_id：{frame.frame_id!r}")

        if frame.frame_id in seen_frame_ids:
            raise ValueError(f"重复 frame_id：{frame.frame_id}")

        seen_frame_ids.add(frame.frame_id)
        timestamp = seconds(frame.timestamp_seconds)

        if not 0 <= timestamp < duration:
            raise ValueError(
                f"frame_id={frame.frame_id} 时间 {timestamp} "
                f"不在 [0, {duration}) 内"
            )

        ordered_frames.append(
            replace(frame, timestamp_seconds=timestamp)
        )

    if not ordered_frames:
        raise ValueError("没有可获取帧，不能建立有效视频分块")

    ordered_frames.sort(
        key=lambda frame: (frame.timestamp_seconds, frame.frame_id)
    )

    # ceil(duration / chunk)，精确计算，避免浮点误差。
    ratio = duration / chunk
    block_count = (
        ratio.numerator + ratio.denominator - 1
    ) // ratio.denominator

    buckets = [[] for _ in range(block_count)]

    for frame in ordered_frames:
        block_id = int(frame.timestamp_seconds // chunk)
        buckets[block_id].append(frame)

    return tuple(
        VideoBlock(
            video_id=video_id,
            video_path=video_path,
            block_id=block_id,
            start_seconds=block_id * chunk,
            end_seconds=min((block_id + 1) * chunk, duration),
            frames=tuple(buckets[block_id]),
        )
        for block_id in range(block_count)
    )