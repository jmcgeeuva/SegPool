"""HPM's training images together with the region map of each crop."""
from torch.utils.data import Dataset

from mask_transform import RandomMaskingGenerator
from segpool.region_cache import CachedSegmentationDataset, SegmentationCache, resolve_cache


class SegpoolImageList(Dataset):
    """((image, bool_masked_pos), region ids) -- MaskTransform's output plus labels.

    The image path is identical to MaskTransform's train transform:
    RandomResizedCrop(scale=(0.2, 1), default ratio, bicubic) -> hflip(0.5) ->
    ToTensor -> ImageNet Normalize, drawing the same RNG calls in the same order.
    CachedSegmentationDataset draws the crop once and applies it to the label
    map too. The random mask is only HPM's fallback; with --learning_loss the
    engine replaces it with the EMA teacher's.
    """

    def __init__(self, base: Dataset, cache_path: str, args):
        # `--seg_cache auto` resolves to the cache of seg_dataset. Image i of the cache must be
        # image i of the ImageListFolder: train.txt is written in cache order.
        cache = SegmentationCache(resolve_cache(getattr(args, "seg_dataset", "stl10"), cache_path))
        self.inner = CachedSegmentationDataset(base, cache, img_size=args.input_size)
        self.masks = RandomMaskingGenerator(args.token_size, args.mask_ratio,
                                            args.mask_regular, args.mask_block)

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, item):
        image, _, ids = self.inner[item]
        return (image, self.masks()), ids
