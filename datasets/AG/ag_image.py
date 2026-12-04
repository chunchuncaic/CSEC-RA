# Modified by Lu He
# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

"""
COCO dataset which returns image_id for evaluation.

Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""
from pathlib import Path

from datasets.AG.pipelines.torchvision_datasets import CocoDetection as TvCocoDetection
from util.misc import get_local_rank, get_local_size
import datasets.AG.pipelines.transforms_single as T
from datasets.AG.utils import ConvertCocoPolysToMask
from datasets.AG.pipelines.transforms_single import make_coco_transforms

class AGImageDataset(TvCocoDetection):
    def __init__(self, img_folder, ann_file, transforms, cache_mode=False, local_rank=0, local_size=1, is_train=False):
        super(AGImageDataset, self).__init__(img_folder, ann_file,
                                            cache_mode=cache_mode, local_rank=local_rank, local_size=local_size)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(transforms)
        self.is_train = is_train
        self._build_video_index()

    def _build_video_index(self):
        """建立独立元数据索引，不改变 self.ids 或原有样本顺序。"""
        self.sample_metadata = []
        self.video_to_indices = {}

        # 用完整视频目录建立路径与标注 video_id 的对应关系。
        # 某些帧缺少 video_id 时，仍可归入同一个视频。
        path_to_video_id = {}
        video_id_to_path = {}
        records = []

        for dataset_idx, image_id in enumerate(self.ids):
            image_info = self.coco.imgs[image_id]

            file_name = image_info.get("file_name")
            if not isinstance(file_name, str) or not file_name.strip():
                raise ValueError(
                    f"image_id={image_id}: 缺少有效 file_name"
                )

            # 兼容标注中使用正斜杠或反斜杠的情况。
            frame_path = Path(file_name.replace("\\", "/"))
            video_path = frame_path.parent.as_posix()

            # 只有文件名、没有视频目录时，不能按路径推断视频身份。
            if video_path == ".":
                video_path = None

            video_id = image_info.get("video_id")

            if video_id is not None:
                if (
                        isinstance(video_id, bool)
                        or not isinstance(video_id, (int, str))
                        or (isinstance(video_id, str) and not video_id.strip())
                ):
                    raise ValueError(
                        f"image_id={image_id}: 无效 video_id={video_id!r}"
                    )

                if video_path is not None:
                    if (
                            video_path in path_to_video_id
                            and path_to_video_id[video_path] != video_id
                    ):
                        raise ValueError(
                            f"视频目录 {video_path!r} 对应多个 video_id"
                        )

                    if (
                            video_id in video_id_to_path
                            and video_id_to_path[video_id] != video_path
                    ):
                        raise ValueError(
                            f"video_id={video_id!r} 对应多个视频目录，"
                            "请检查是否存在身份冲突"
                        )

                    path_to_video_id[video_path] = video_id
                    video_id_to_path[video_id] = video_path

            records.append(
                (
                    dataset_idx,
                    image_id,
                    image_info,
                    file_name,
                    frame_path,
                    video_path,
                    video_id,
                )
            )

        for (
                dataset_idx,
                image_id,
                image_info,
                file_name,
                frame_path,
                video_path,
                video_id,
        ) in records:
            # 优先保留真实标注 ID；缺失时使用同目录的已有 ID。
            if video_id is None:
                if video_path is None:
                    raise ValueError(
                        f"image_id={image_id}: 缺少 video_id，"
                        "且无法从 file_name 确定视频目录"
                    )

                if video_path in path_to_video_id:
                    video_id = path_to_video_id[video_path]
                else:
                    # 使用路径身份，不生成随机或顺序编号。
                    # 加前缀以区分路径身份与原始标注 ID。
                    video_id = f"path:{video_path}"

                    if video_id in video_id_to_path:
                        raise ValueError(
                            f"路径构建的 video_id={video_id!r} "
                            "与原始标注 ID 冲突"
                        )

            # 优先使用标注帧号；缺失时只解析纯数字文件名。
            frame_id = image_info.get("frame_id")
            frame_id_source = "annotation"

            if frame_id is None:
                frame_id = frame_path.stem
                frame_id_source = "filename"

            if isinstance(frame_id, bool):
                valid_frame_id = False
            elif isinstance(frame_id, int):
                valid_frame_id = frame_id >= 0
            elif isinstance(frame_id, str):
                valid_frame_id = (
                        bool(frame_id)
                        and frame_id.isascii()
                        and frame_id.isdigit()
                )
            else:
                valid_frame_id = False

            if not valid_frame_id:
                raise ValueError(
                    f"image_id={image_id}: 无法确定可靠的数字帧号，"
                    f"frame_id={frame_id!r}, file_name={file_name!r}"
                )

            metadata = {
                "dataset_idx": dataset_idx,
                "image_id": image_id,
                "video_id": video_id,
                "frame_id": int(frame_id),
                "frame_id_source": frame_id_source,
                "file_name": file_name,
                "temporal_index": None,
            }

            self.sample_metadata.append(metadata)
            self.video_to_indices.setdefault(video_id, []).append(
                dataset_idx
            )

        # 只排序新增的视频索引，不排序 self.ids。
        for video_id, indices in self.video_to_indices.items():
            indices.sort(
                key=lambda idx: self.sample_metadata[idx]["frame_id"]
            )

            previous_frame_id = None

            for temporal_index, dataset_idx in enumerate(indices):
                metadata = self.sample_metadata[dataset_idx]
                frame_id = metadata["frame_id"]

                if (
                        previous_frame_id is not None
                        and frame_id <= previous_frame_id
                ):
                    raise ValueError(
                        f"video_id={video_id!r}: 存在重复帧号 "
                        f"{frame_id}，请检查标注；不会自动删除样本"
                    )

                metadata["temporal_index"] = temporal_index
                previous_frame_id = frame_id

    def get_metadata(self, dataset_idx):
        """返回样本元数据副本，不读取图像或改变 target。"""
        if not 0 <= dataset_idx < len(self.sample_metadata):
            raise IndexError(
                f"dataset_idx={dataset_idx} 超出 Dataset 范围"
            )

        return dict(self.sample_metadata[dataset_idx])

    def get_video_indices(self, video_id):
        """返回指定视频按真实帧号排序的 Dataset 下标副本。"""
        if video_id not in self.video_to_indices:
            raise KeyError(f"未知 video_id={video_id!r}")

        return list(self.video_to_indices[video_id])


    def __getitem__(self, idx):
        """
        Args:
            index (int): Index
        Returns:
            tuple: Tuple (image, target). target is the object returned by ``coco.loadAnns``.
        """
        # idx若为675834，则img_id为675835(img_id=idx+1)
        coco = self.coco
        img_id = self.ids[idx]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        # print(ann_ids)
        target = coco.loadAnns(ann_ids)

        path = coco.loadImgs(img_id)[0]['file_name']

        img = self.get_image(path)
        # print(img.shape)
        image_id = img_id
        target = {'image_id': image_id, 'annotations': target}

        img, target = self.prepare(img, target)
        if not self.is_train:
            target['img_path'] = path
            
        return img, target



def build(image_set, args):
    root = Path(args.data_path)
    assert root.exists(), f'provided Action Genome path {root} does not exist'
    PATHS = {
        "train": (root, root / "annotations" / 'ag_train_coco_style.json'),
        "val": (root, root / "annotations" / 'ag_test_coco_style.json'),
    }
    img_folder, anno_file = PATHS[image_set]
    dataset = AGImageDataset(img_folder, anno_file, transforms=make_coco_transforms(image_set, args.image_size), cache_mode=args.cache_mode, local_rank=get_local_rank(), local_size=get_local_size(), is_train=(not args.eval))

    return dataset
