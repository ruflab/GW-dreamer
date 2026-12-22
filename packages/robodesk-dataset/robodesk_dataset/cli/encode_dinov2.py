from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor
from tqdm import tqdm


class RobodeskDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        assert split in ("train", "val", "test"), "Invalid split"

        self.dataset_path = Path(dataset_path)
        self.split = split
        self.image_path = (self.dataset_path / self.split).resolve()
        self.transform = transform
        self._dataset_size: int | None = None

    @property
    def dataset_size(self) -> int:
        if self._dataset_size is None:
            self._dataset_size = self._get_dataset_length()
        return self._dataset_size

    def _get_dataset_length(self) -> int:
        size = 0
        for file in self.image_path.iterdir():
            if file.suffix == ".png":
                size += 1
        return size

    def __len__(self) -> int:
        return self.dataset_size

    def __getitem__(self, index: int):
        path = self.image_path / f"{index}.png"
        with Image.open(path) as image:
            image = image.convert("RGB")

            if self.transform is not None:
                return self.transform(image)
            return image


if __name__ == '__main__':

    dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
    dino = dino.to('cuda')
    dino.eval()

    transform = Compose([Resize((224, 224)), ToTensor()])

    path = 'data/Robodesk/combined_data'

    split_list = ['train', 'val', 'test']

    for split in split_list:

        dataset = RobodeskDataset(path, split, transform)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=256)

        images_dino = []

        for batch in tqdm(dataloader):
            with torch.no_grad():
                dino_lat = dino(batch.to('cuda'))

                images_dino.append(dino_lat.cpu())

        images_dino = torch.cat(images_dino, 0)
        images_dino = images_dino.numpy()

        np.save(path + f'/{split}_dinov2.npy', images_dino)
