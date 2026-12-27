from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from skimage import io
from tqdm.auto import tqdm


def normalize_palette(palette):
    return {int(k): tuple(v) for k, v in palette.items()}


def convert_to_color(arr_2d, palette):
    palette = normalize_palette(palette)
    arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)
    for class_idx, color in palette.items():
        arr_3d[arr_2d == class_idx] = color
    return arr_3d


def convert_from_color(arr_3d, palette):
    arr_2d = np.zeros((arr_3d.shape[0], arr_3d.shape[1]), dtype=np.int64)
    for color, class_idx in palette.items():
        arr_2d[np.all(arr_3d == np.array(color).reshape(1, 1, 3), axis=2)] = class_idx
    return arr_2d


def sliding_window(top, step=10, window_size=(20, 20)):
    for x in range(0, top.shape[0], step):
        if x + window_size[0] > top.shape[0]:
            x = top.shape[0] - window_size[0]
        for y in range(0, top.shape[1], step):
            if y + window_size[1] > top.shape[1]:
                y = top.shape[1] - window_size[1]
            yield x, y, window_size[0], window_size[1]


def _read_modal_image(path: str, expected_channels: int, normalize_minmax: bool = False) -> np.ndarray:
    arr = io.imread(path).astype(np.float32)

    if normalize_minmax:
        arr_min, arr_max = float(arr.min()), float(arr.max())
        denom = arr_max - arr_min
        arr = (arr - arr_min) / denom if denom > 0 else np.zeros_like(arr, dtype=np.float32)
    else:
        arr = arr / 255.0

    if expected_channels == 1:
        if arr.ndim == 3:
            arr = arr[..., 0]
        return arr.astype(np.float32)

    if arr.ndim == 2:
        if expected_channels == 1:
            return arr.astype(np.float32)
        raise ValueError(
            f'Expected {expected_channels} channels, but got a single-channel image: {path}'
        )

    if arr.ndim != 3:
        raise ValueError(f'Unsupported image shape {arr.shape} for file: {path}')

    if arr.shape[2] < expected_channels:
        raise ValueError(
            f'Expected at least {expected_channels} channels, '
            f'but got {arr.shape[2]} channels in file: {path}'
        )

    arr = arr[..., :expected_channels]
    return arr.transpose((2, 0, 1)).astype(np.float32)


def _read_color_label(path: str, palette, ignore_index=-1) -> np.ndarray:
    label_rgb = io.imread(path)
    if label_rgb.ndim == 2:
        return label_rgb.astype(np.int64)
    invert_palette = {tuple(v): int(k) for k, v in normalize_palette(palette).items()}
    return convert_from_color(label_rgb, invert_palette).astype(np.int64)


class FolderModalDataset(torch.utils.data.Dataset):
    sliding_inference = False

    def __init__(
            self,
            data_dir: str,
            split: str,
            color_map: dict,
            in_chans,
            gt_suffixes: Tuple[str, ...] = ('.tif', '.png'),
            ignore_index: int = -1,
    ):
        super().__init__()
        self.data_dir = Path(data_dir) / split
        self.color_map = normalize_palette(color_map)
        self.ignore_index = int(ignore_index)
        self.in_chans = list(in_chans)
        self.opt_channels = int(self.in_chans[0])
        self.sar_channels = int(self.in_chans[1])

        gt_dir = self.data_dir / 'GT'
        filenames = []
        for suffix in gt_suffixes:
            filenames.extend([p.name for p in gt_dir.glob(f'*{suffix}')])
        filenames = sorted(set(filenames))

        self.ids = [Path(name).stem for name in filenames]
        self.samples = []

        for filename in tqdm(filenames, desc=f'Loading {split} set', unit='file'):
            opt = _read_modal_image(
                str(self.data_dir / 'OPT' / filename),
                expected_channels=self.opt_channels,
                normalize_minmax=False,
            )

            sar = _read_modal_image(
                str(self.data_dir / 'SAR' / filename),
                expected_channels=self.sar_channels,
                normalize_minmax=False,
            )

            gt_class = _read_color_label(
                str(self.data_dir / 'GT' / filename),
                self.color_map,
                ignore_index=self.ignore_index,
            )
            gt_class = torch.from_numpy(gt_class).long()

            self.samples.append(
                (
                    torch.from_numpy(opt),
                    torch.from_numpy(sar),
                    gt_class,
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        opt, sar, gt = self.samples[idx]
        return opt, sar, gt, self.ids[idx]


class WHUDataset(FolderModalDataset):
    def __init__(self, data_dir: str, split: str, color_map: dict, in_chans, ignore_index=-1):
        super().__init__(
            data_dir=data_dir,
            split=split,
            color_map=color_map,
            in_chans=in_chans,
            gt_suffixes=('.tif',),
            ignore_index=ignore_index,
        )


class NYUv2Dataset(torch.utils.data.Dataset):
    sliding_inference = False
    valid_n_classes = {13, 40, 894}
    split_files = {'train': 'train.txt', 'test': 'test.txt'}

    default_depth_mean = 2841.94941272766
    default_depth_std = 1417.2594281672277

    rgb_mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    rgb_std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def __init__(
            self,
            data_dir: str,
            split: str,
            in_chans,
            n_classes: int = 13,
            depth_mode: str = 'refined',
            window_size=(256, 256),
            augmentation: bool = True,
            train_random_rescale=(1.0, 1.4),
            depth_mean: float = None,
            depth_std: float = None,
            ignore_index: int = -1,
            cache: bool = False,
            test_resize=None,
    ):
        super().__init__()

        if split not in {'train', 'test'}:
            raise ValueError(f"NYUv2 split must be 'train' or 'test', got {split!r}")

        if int(n_classes) not in self.valid_n_classes:
            raise ValueError(
                f'NYUv2 n_classes must be one of {sorted(self.valid_n_classes)}, '
                f'got {n_classes}'
            )

        if depth_mode not in {'refined', 'raw'}:
            raise ValueError(f"depth_mode must be 'refined' or 'raw', got {depth_mode!r}")

        self.root = Path(data_dir)
        self.data_dir = self.root / split
        self.split = split

        self.in_chans = list(in_chans)
        self.opt_channels = int(self.in_chans[0])
        self.depth_channels = int(self.in_chans[1])

        self.n_classes = int(n_classes)
        self.depth_mode = depth_mode
        self.depth_dir = 'depth_raw' if depth_mode == 'raw' else 'depth'
        self.label_dir = f'labels_{self.n_classes}'

        self.window_size = tuple(int(x) for x in window_size)
        self.augmentation = bool(augmentation) and split == 'train'
        self.train_random_rescale = tuple(float(x) for x in train_random_rescale)

        self.depth_mean = float(self.default_depth_mean if depth_mean is None else depth_mean)
        self.depth_std = float(self.default_depth_std if depth_std is None else depth_std)

        self.ignore_index = int(ignore_index)
        self.cache = bool(cache)
        self.test_resize = None if test_resize is None else tuple(int(x) for x in test_resize)
        self._cache = {}

        for sub_dir in ['rgb', self.depth_dir, self.label_dir]:
            path = self.data_dir / sub_dir
            if not path.is_dir():
                raise FileNotFoundError(f'Missing NYUv2 directory: {path}')

        split_file = self.root / self.split_files[split]
        if split_file.is_file():
            ids = np.loadtxt(split_file, dtype=str)
            ids = np.atleast_1d(ids).tolist()
            self.ids = [str(x) for x in ids]
        else:
            self.ids = sorted(p.stem for p in (self.data_dir / self.label_dir).glob('*.png'))

        if len(self.ids) == 0:
            raise RuntimeError(f'No NYUv2 samples found in {self.data_dir / self.label_dir}')

        self.rgb_files = [
            self.data_dir / 'rgb' / f'{sample_id}.png'
            for sample_id in self.ids
        ]
        self.depth_files = [
            self.data_dir / self.depth_dir / f'{sample_id}.png'
            for sample_id in self.ids
        ]
        self.label_files = [
            self.data_dir / self.label_dir / f'{sample_id}.png'
            for sample_id in self.ids
        ]

        for path in self.rgb_files + self.depth_files + self.label_files:
            if not path.is_file():
                raise FileNotFoundError(f'{path} is not a file')

    def __len__(self):
        return len(self.ids)

    @staticmethod
    def _resize_sample(image, depth, label, out_hw):
        out_h, out_w = int(out_hw[0]), int(out_hw[1])

        image = cv2.resize(
            image,
            (out_w, out_h),
            interpolation=cv2.INTER_LINEAR,
        )

        depth = cv2.resize(
            depth,
            (out_w, out_h),
            interpolation=cv2.INTER_NEAREST,
        )

        label = cv2.resize(
            label,
            (out_w, out_h),
            interpolation=cv2.INTER_NEAREST,
        )

        return image, depth, label

    @staticmethod
    def _random_hsv(image):
        img_u8 = np.clip(image, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(img_u8, cv2.COLOR_RGB2HSV).astype(np.float32)

        h_factor = np.random.uniform(0.9, 1.1)
        s_factor = np.random.uniform(0.9, 1.1)
        v_shift = np.random.uniform(-25.0, 25.0)

        hsv[..., 0] = np.mod(hsv[..., 0] * h_factor, 180.0)
        hsv[..., 1] = np.clip(hsv[..., 1] * s_factor, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] + v_shift, 0, 255)

        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return image.astype(np.float32)

    def _load_raw(self, idx):
        cached = self._cache.get(idx)
        if cached is not None:
            image, depth, label = cached
            return image.copy(), depth.copy(), label.copy()

        image = cv2.imread(str(self.rgb_files[idx]), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(self.rgb_files[idx])

        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = image[..., :self.opt_channels].astype(np.float32)

        depth = cv2.imread(str(self.depth_files[idx]), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(self.depth_files[idx])

        if depth.ndim == 3:
            depth = depth[..., 0]

        # MMANet offline conversion stores NYUv2 depth in millimetres.
        depth = depth.astype(np.float32)

        label = cv2.imread(str(self.label_files[idx]), cv2.IMREAD_UNCHANGED)
        if label is None:
            raise FileNotFoundError(self.label_files[idx])

        if label.ndim == 3:
            label = label[..., 0]

        label = label.astype(np.int64)

        if self.cache:
            self._cache[idx] = (image.copy(), depth.copy(), label.copy())

        return image, depth, label

    def _train_preprocess(self, image, depth, label):
        scale = np.random.uniform(
            min(self.train_random_rescale),
            max(self.train_random_rescale),
        )

        out_hw = (
            round(image.shape[0] * scale),
            round(image.shape[1] * scale),
        )

        image, depth, label = self._resize_sample(image, depth, label, out_hw)

        crop_h, crop_w = self.window_size
        h, w = image.shape[:2]

        if h <= crop_h or w <= crop_w:
            image, depth, label = self._resize_sample(
                image,
                depth,
                label,
                self.window_size,
            )
        else:
            top = np.random.randint(0, h - crop_h)
            left = np.random.randint(0, w - crop_w)

            image = image[top:top + crop_h, left:left + crop_w, :]
            depth = depth[top:top + crop_h, left:left + crop_w]
            label = label[top:top + crop_h, left:left + crop_w]

        if self.augmentation:
            image = self._random_hsv(image)

            if np.random.rand() > 0.5:
                image = np.fliplr(image).copy()
                depth = np.fliplr(depth).copy()
                label = np.fliplr(label).copy()

        return image, depth, label

    def _test_preprocess(self, image, depth, label):
        if self.test_resize is not None:
            image, depth, label = self._resize_sample(
                image,
                depth,
                label,
                self.test_resize,
            )

        return image, depth, label

    def _to_tensor_and_normalize(self, image, depth, label):
        valid = (label >= 1) & (label <= self.n_classes)

        target = np.full(
            label.shape,
            self.ignore_index,
            dtype=np.int64,
        )
        target[valid] = label[valid] - 1

        image = image.transpose(2, 0, 1).astype(np.float32) / 255.0
        image = (image - self.rgb_mean[:image.shape[0]]) / self.rgb_std[:image.shape[0]]

        depth_invalid = depth == 0
        depth = (depth.astype(np.float32) - self.depth_mean) / self.depth_std

        if self.depth_mode == 'raw':
            depth[depth_invalid] = 0.0

        if self.depth_channels == 1:
            depth = depth[None, :, :]
        else:
            depth = np.repeat(depth[None, :, :], self.depth_channels, axis=0)

        return (
            torch.from_numpy(image).float(),
            torch.from_numpy(depth).float(),
            torch.from_numpy(target).long(),
        )

    def __getitem__(self, idx):
        image, depth, label = self._load_raw(idx)

        if self.split == 'train':
            image, depth, label = self._train_preprocess(image, depth, label)
        else:
            image, depth, label = self._test_preprocess(image, depth, label)

        image, depth, target = self._to_tensor_and_normalize(image, depth, label)

        return image, depth, target, self.ids[idx]


def build_datasets(dataset_cfg, training_cfg):
    name = dataset_cfg.name
    palette = normalize_palette(dataset_cfg.palette)
    ignore_index = int(dataset_cfg.ignore_index)

    if name == 'WHU':
        data_root = dataset_cfg.data_root
        in_chans = dataset_cfg.in_chans
        train_dataset = WHUDataset(data_root, split='train', color_map=palette, in_chans=in_chans,
                                   ignore_index=ignore_index)
        test_dataset = WHUDataset(data_root, split='test', color_map=palette, in_chans=in_chans,
                                  ignore_index=ignore_index)
        return train_dataset, test_dataset

    if name == 'NYUv2':
        data_root = dataset_cfg.data_root
        in_chans = dataset_cfg.in_chans

        n_classes = int(dataset_cfg.n_classes)
        depth_mode = 'refined'
        ignore_index = int(-1)

        depth_mean = 2841.94941272766
        depth_std = 1417.2594281672277

        aug_scale_min = float(1.0)
        aug_scale_max = float(1.4)

        train_dataset = NYUv2Dataset(
            data_dir=data_root,
            split='train',
            in_chans=in_chans,
            n_classes=n_classes,
            depth_mode=depth_mode,
            window_size=training_cfg.window_size,
            augmentation=bool(training_cfg.augmentation),
            train_random_rescale=(aug_scale_min, aug_scale_max),
            depth_mean=depth_mean,
            depth_std=depth_std,
            ignore_index=ignore_index,
            cache=bool(training_cfg.cache),
            test_resize=None,
        )

        test_dataset = NYUv2Dataset(
            data_dir=data_root,
            split='test',
            in_chans=in_chans,
            n_classes=n_classes,
            depth_mode=depth_mode,
            window_size=training_cfg.window_size,
            augmentation=False,
            depth_mean=depth_mean,
            depth_std=depth_std,
            ignore_index=ignore_index,
            cache=bool(training_cfg.cache),
            test_resize=None,
        )

        return train_dataset, test_dataset

    raise ValueError(f'Unsupported dataset: {name}')
