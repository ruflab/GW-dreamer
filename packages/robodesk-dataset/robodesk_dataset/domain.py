from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Generic, NamedTuple, TypedDict, TypeVar

import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class DomainDesc:
    base: str
    kind: str


class DomainType(Enum):
    """
    Different domain types available. Each model type is
    described as with a `DomainDesc` which represents a base type and a kind.

    For example "v_latents" has a base of "v" as it a special representation of
    the visual domain.
    """

    v = DomainDesc("v", "v")  # Uses images and visual VAE to encode images
    # Uses pre-saved latent representations extracted from the visual VAE
    v_latents = DomainDesc("v", "v_latents")
    v_dinov2 = DomainDesc("v", "v_dinov2")
    attr = DomainDesc("attr", "attr")
    raw_attr = DomainDesc("attr", "raw_attr")
    raw_text = DomainDesc("t", "raw_text")  # raw text representations (str)
    t = DomainDesc("t", "t")  # loads BERT representations of the raw text


# TODO: Consider handling CPU usage
# with a workaround in:
# https://github.com/pytorch/pytorch/issues/13246#issuecomment-905703662


_T = TypeVar("_T")


class DataDomain(ABC, Generic[_T]):
    """
    Base class for a domain of the RobodeskDataset.
    All domains extend this base class and implement the
    __getitem__ and __len__ methods.
    """

    @abstractmethod
    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        transform: Callable[[Any], _T] | None = None,
        additional_args: dict[str, Any] | None = None,
    ) -> None:
        """
        Params:
            dataset_path (str | pathlib.Path): Path to the dataset.
            split (str): The split of the dataset to use. One of "train", "val", "test".
            transform (Any -> Any): Optional transform to apply to the data.
            additional_args (dict[str, Any]): Optional additional arguments to pass
                to the domain.
        """
        ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, index: int) -> _T: ...


class RobodeskImages(DataDomain):
    """
    Domain for the images of the RobodeskDataset.
    """

    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        transform: Callable[[Image.Image], Any] | None = None,
        additional_args: dict[str, Any] | None = None,
    ) -> None:
        assert split in ("train", "val", "test"), "Invalid split"

        self.dataset_path = Path(dataset_path)
        self.split = split
        self.image_path = (self.dataset_path / self.split).resolve()
        self.transform = transform
        self.additional_args = additional_args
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
        """
        Params:
            index: The index of the image to retrieve.
        Returns:
            A PIL image at the given index.
        """
        path = self.image_path / f"{index}.png"
        with Image.open(path) as image:
            image = image.convert("RGB")

            if self.transform is not None:
                return self.transform(image)
            return image


class PretrainedVisualAdditionalArgs(TypedDict):
    presaved_path: str
    use_unpaired: bool


class RobodeskPretrainedVisual(DataDomain):
    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        transform: Callable[[torch.Tensor], Any] | None = None,
        additional_args: PretrainedVisualAdditionalArgs | None = None,
    ) -> None:
        assert split in ("train", "val", "test"), "Invalid split"

        self.dataset_path = Path(dataset_path)
        self.split = split
        self.transform = transform
        default_args = PretrainedVisualAdditionalArgs(
            presaved_path=".", use_unpaired=False
        )
        self.additional_args = default_args
        if additional_args is not None:
            self.additional_args.update(additional_args)

        self.presaved_path = (
            self.dataset_path
            / f"saved_latents/{split}/{self.additional_args['presaved_path']}"
        )
        self.latents = torch.from_numpy(np.load(self.presaved_path.resolve()))
        self.dataset_size = self.latents.size(0)

        if self.additional_args["use_unpaired"]:
            assert (self.dataset_path / f"{split}_unpaired.npy").exists()
            unpaired = np.load(self.dataset_path / f"{split}_unpaired.npy")
            self.unpaired = torch.from_numpy(unpaired[:, 1]).float()
        else:
            self.unpaired = torch.zeros((self.latents.size(0),)).float()

    def __len__(self) -> int:
        return self.dataset_size

    def __getitem__(self, index: int):
        if self.additional_args["use_unpaired"]:
            x = torch.cat(
                [self.latents[index], self.unpaired[index].unsqueeze(0)], dim=0
            )
        else:
            x = self.latents[index]
        return x


class RobodeskAttributes(DataDomain):
    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        transform: Callable[[torch.Tensor], Any] | None = None,
        additional_args: None = None
    ) -> None:
        assert split in ("train", "val", "test"), "Invalid split"

        self.dataset_path = Path(dataset_path).resolve()
        self.split = split
        self.labels: torch.Tensor = torch.from_numpy(
            np.load(self.dataset_path / f"{split}_labels.npy")
        )
        self.transform = transform

        self.dataset_size = self.labels.size(0)

    def __len__(self) -> int:
        return self.dataset_size

    def __getitem__(self, index: int):
        """
        Returns:
            An Attribute named tuple at the given index.
        """
        label = self.labels[index]

        if self.transform is not None:
            return self.transform(label)
        return label


class RobodeskDinoV2(DataDomain):
    def __init__(
        self,
        dataset_path: str | Path,
        split: str,
        transform: Callable[[torch.Tensor], Any] | None = None,
        additional_args: None = None,
    ) -> None:
        assert split in ("train", "val", "test"), "Invalid split"

        self.dataset_path = Path(dataset_path)
        self.split = split
        self.transform = transform

        self.presaved_path = (
            self.dataset_path
            / f"{split}_dinov2.npy"
        )
        self.latents = torch.from_numpy(np.load(self.presaved_path.resolve()))
        self.dataset_size = self.latents.size(0)

    def __len__(self) -> int:
        return self.dataset_size

    def __getitem__(self, index: int):
        return self.latents[index]


DEFAULT_DOMAINS: dict[str, type[DataDomain]] = {
    "v": RobodeskImages,
    "v_latents": RobodeskPretrainedVisual,
    "v_dinov2": RobodeskDinoV2,
    "attr": RobodeskAttributes,
    "raw_attr": RobodeskAttributes,
}


def get_default_domains(
    domains: Iterable[DomainDesc | str],
) -> dict[DomainDesc, type[DataDomain]]:
    domain_classes = {}
    for domain in domains:
        if isinstance(domain, str):
            domain = DomainType[domain].value
        domain_classes[domain] = DEFAULT_DOMAINS[domain.kind]
    return domain_classes


def get_default_domains_dataset(
    domains: Iterable[DomainDesc | str],
    dataset_path: str | Path,
    split: str,
    transforms: Mapping[str, Callable[[Any], Any]],
    domain_args: Mapping[str, Any] = {},
) -> dict[DomainDesc, DataDomain]:
    domain_classes = {}
    for domain in domains:
        if isinstance(domain, str):
            domain = DomainType[domain].value
        domain_classes[domain] = DEFAULT_DOMAINS[domain.kind](
            dataset_path,
            split,
            transforms[domain.kind],
            domain_args.get(domain.kind, None),
        )
    return domain_classes
