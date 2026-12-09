import json
import subprocess
import tempfile


def get_video_size(video_path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_streams",
        "-of", "json",
        str(video_path),
    ])
    stream = json.loads(output)["streams"][0]

    # 暂不自动处理旋转，避免图像尺寸与标注坐标错位。
    rotations = [
        stream.get("tags", {}).get("rotate", 0)
    ]
    rotations.extend(
        item.get("rotation", 0)
        for item in stream.get("side_data_list", [])
    )

    if any(float(value) % 360 != 0 for value in rotations):
        raise ValueError("视频存在旋转信息，需先确认标注坐标约定")

    return int(stream["width"]), int(stream["height"])


def read_exact(pipe, byte_count):
    """管道一次 read 不一定返回完整一帧。"""
    data = bytearray()

    while len(data) < byte_count:
        part = pipe.read(byte_count - len(data))
        if not part:
            raise RuntimeError(
                f"视频提前结束：需要 {byte_count} 字节，"
                f"实际读到 {len(data)} 字节"
            )
        data.extend(part)

    return bytes(data)


def iter_block_frames(blocks, target_fps=None):
    """
    顺序解码一个完整视频，不抽帧、不保存图片。

    每次返回：
        block, frame_ref, rgb_bytes, width, height

    rgb_bytes 为 RGB、HWC 顺序的原始字节。
    本接口要求 blocks 覆盖整个视频，不能只传中间一个块。
    """
    blocks = tuple(blocks)
    if not blocks:
        raise ValueError("blocks 为空")

    video_path = blocks[0].video_path
    video_id = blocks[0].video_id
    # 降采样后 decode_index 是稀疏的原始帧索引，只要求严格递增。
    previous_index = -1
    # 流里下一个待读帧的位置；按需向前跳到 block.frames 要求的索引。
    stream_index = 0

    for block_id, block in enumerate(blocks):
        if (
            block.video_path != video_path
            or block.video_id != video_id
        ):
            raise ValueError("一次只能读取同一个视频")

        if block.block_id != block_id:
            raise ValueError("Block 编号不连续")

        if block_id > 0:
            if blocks[block_id - 1].end_seconds != block.start_seconds:
                raise ValueError("Block 时间区间不连续")

        for frame in block.frames:
            if frame.decode_index <= previous_index:
                raise ValueError("帧解码索引必须严格递增")

            if not (
                block.start_seconds
                <= frame.timestamp_seconds
                < block.end_seconds
            ):
                raise ValueError("帧时间戳不属于当前 Block")

            previous_index = frame.decode_index

    width, height = get_video_size(video_path)
    frame_bytes = width * height * 3

    command = [
        "ffmpeg", "-v", "error",
        "-threads", "1",
        "-noautorotate",
        "-i", str(video_path),
        "-map", "0:v:0",
        "-an", "-sn", "-dn",
        "-vsync", "0",
        "-pix_fmt", "rgb24",
        "-threads", "1",
        "-f", "rawvideo",
        "pipe:1",
    ]

    # stderr 写临时文件，避免错误输出堵塞管道。
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=errors,
        )

        try:
            for block in blocks:
                for frame in block.frames:
                    # 降采样后索引是稀疏的：把中间不需要的帧读出来丢掉。
                    while stream_index < frame.decode_index:
                        read_exact(process.stdout, frame_bytes)
                        stream_index += 1
                    rgb = read_exact(process.stdout, frame_bytes)
                    stream_index += 1
                    yield block, frame, rgb, width, height

            # 应正好读取全部原视频帧，不能还有额外图像。
            # 末尾剩余帧属正常（降采样跳过了它们），不再报错。

            return_code = process.wait()
            if return_code != 0:
                errors.seek(0)
                message = errors.read().decode(
                    "utf-8", errors="replace"
                )
                raise RuntimeError(f"ffmpeg 解码失败：{message}")

        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()