"""AG视频元数据读取，不负责模型推理或测试。"""

from pathlib import Path

import ijson
class SelectedVideoMetadata:
    """只提供 AG 分块适配器所需的元数据查询接口。"""

    def __init__(self, video_id, metadata_by_index):
        self.video_id = video_id
        self.metadata_by_index = metadata_by_index
        self.indices = sorted(
            metadata_by_index,
            key=lambda idx: metadata_by_index[idx]["frame_id"],
        )

    def get_video_indices(self, video_id):
        if video_id != self.video_id:
            raise KeyError(video_id)
        return list(self.indices)

    def get_metadata(self, dataset_idx):
        return dict(self.metadata_by_index[dataset_idx])


def load_selected_video_metadata(annotation_path, video_name):
    """
    流式读取 images，保留指定视频元数据。

    dataset_idx 按全体 image_id 排序确定，
    与当前 CocoDetection 的 self.ids 顺序一致。
    不读取 annotations 中的实体和关系内容。
    """
    all_image_ids = []
    selected_images = []

    with annotation_path.open("rb") as handle:
        for image in ijson.items(handle, "images.item"):
            image_id = image["id"]

            if isinstance(image_id, bool) or not isinstance(image_id, int):
                raise ValueError(f"无效 image_id：{image_id!r}")

            all_image_ids.append(image_id)

            file_name = image.get("file_name")
            if not isinstance(file_name, str):
                raise ValueError(f"image_id={image_id} 缺少有效路径")

            path = Path(file_name.replace("\\", "/"))
            if path.parent.name == video_name:
                selected_images.append(image)

    if not selected_images:
        raise ValueError(f"所选 split 中未找到视频：{video_name}")

    if len(all_image_ids) != len(set(all_image_ids)):
        raise ValueError("JSON 中存在重复 image_id")

    # 只保留全体 image_id，不加载全部 annotations。
    rank_by_image_id = {
        image_id: idx
        for idx, image_id in enumerate(sorted(all_image_ids))
    }

    video_ids = {image.get("video_id") for image in selected_images}
    if len(video_ids) != 1 or None in video_ids:
        raise ValueError("所选视频缺少 video_id 或对应多个 video_id")

    video_id = next(iter(video_ids))

    # 防止只按文件夹末级名称选择时误合并不同目录。
    video_paths = {
        Path(image["file_name"].replace("\\", "/")).parent.as_posix()
        for image in selected_images
    }
    if len(video_paths) != 1:
        raise ValueError("所选视频名称对应多个目录，需要进一步消除歧义")

    metadata_by_index = {}
    seen_frame_ids = set()

    for image in selected_images:
        frame_id = image.get("frame_id")

        if (
            isinstance(frame_id, bool)
            or not isinstance(frame_id, int)
            or frame_id < 0
        ):
            raise ValueError(f"缺少有效原始 frame_id：{frame_id!r}")

        if frame_id in seen_frame_ids:
            raise ValueError(f"重复标注帧号：{frame_id}")
        seen_frame_ids.add(frame_id)

        dataset_idx = rank_by_image_id[image["id"]]
        metadata_by_index[dataset_idx] = {
            "dataset_idx": dataset_idx,
            "video_id": video_id,
            "image_id": image["id"],
            "frame_id": frame_id,
            "file_name": image["file_name"],
        }

    metadata_view = SelectedVideoMetadata(
        video_id,
        metadata_by_index,
    )

    expected_annotations = {
        metadata["frame_id"]: idx
        for idx, metadata in metadata_by_index.items()
    }

    return metadata_view, video_id, expected_annotations
