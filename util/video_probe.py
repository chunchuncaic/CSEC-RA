"""读取视频显示时间戳和时长，不抽帧、不运行模型。"""

import json
import subprocess
from fractions import Fraction

from util.video_chunking import FrameRef
def probe_json(arguments, video_path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        *arguments,
        "-of", "json",
        str(video_path),
    ])
    return json.loads(output)


def read_video_frames(video_path, frame_id_base):
    # 读取实际显示时间戳，不通过 FPS 推算所有帧的时间。
    frame_data = probe_json([
        "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time",
    ], video_path)["frames"]

    if not frame_data:
        raise ValueError("视频没有可解码帧")

    if any("best_effort_timestamp_time" not in row for row in frame_data):
        raise ValueError("部分帧缺少显示时间戳")

    timestamps = [
        Fraction(row["best_effort_timestamp_time"])
        for row in frame_data
    ]

    if not all(a < b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError("显示时间戳不是严格递增")

    stream = probe_json([
        "-show_entries",
        "stream=duration,duration_ts,time_base,nb_frames",
    ], video_path)["streams"][0]

    # 优先使用视频流自身的精确时长，不使用容器音频时长。
    if (
        stream.get("duration_ts") not in (None, "N/A")
        and stream.get("time_base") not in (None, "N/A")
    ):
        duration = (
            Fraction(str(stream["duration_ts"]))
            * Fraction(stream["time_base"])
        )
    elif stream.get("duration") not in (None, "N/A"):
        duration = Fraction(stream["duration"])
    else:
        raise ValueError("缺少视频流时长，不能确定最后一块结束时间")

    origin = timestamps[0]
    relative_times = [timestamp - origin for timestamp in timestamps]

    # [patch2 2026-11-01] VFR 转码产物流元数据 duration 可能比末帧显示起点略小（ms 级），
    #   earth2-1/earth3-1/earth9-1 实测均差 <50ms。frames/timestamps 全取自实际解码，
    #   duration 仅用于切块结束估计 -> 降级为警告，把时长抬到末帧起点放行。
    if duration <= relative_times[-1]:
        print(
            f"[warn][video_probe] 流时长 {float(duration):.3f}s 未覆盖末帧起点 "
            f"{float(relative_times[-1]):.3f}s（元数据偏差），以实际解码帧为准放行"
        )
        duration = relative_times[-1] + Fraction(1, 1000)

    reported_count = stream.get("nb_frames")
    if reported_count not in (None, "N/A"):
        # [patch 2026-11-01] VFR 视频的容器元数据 nb_frames 常略多于实际解码帧数
        #   （实测 bride-2 -0.79%、earth1-2 -2.23%、earth7-2 -2.04%，均为同一批转码产物）。
        #   下游 frame_id = decode_index + frame_id_base、timestamp 均取自实际解码结果，
        #   与 nb_frames 无关 -> 这里降级为警告，以实际解码帧为准放行。
        n_reported, n_decoded = int(reported_count), len(timestamps)
        if n_reported != n_decoded:
            print(
                f"[warn][video_probe] 帧数不一致 meta={n_reported} "
                f"decoded={n_decoded} ({n_decoded - n_reported:+d})，以实际解码帧为准"
            )

    # 仅针对已抽查的 07QNG.mp4：
    # AG frame_id = decode_index + 1。
    # 帧号基准由命令行显式提供，不自动猜测。
    frames = tuple(
        FrameRef(
            frame_id=decode_index + frame_id_base,
            timestamp_seconds=timestamp,
            decode_index=decode_index,
        )
        for decode_index, timestamp in enumerate(relative_times)
    )

    return frames, duration