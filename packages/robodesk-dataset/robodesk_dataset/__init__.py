from pathlib import Path

import robodesk_dataset.cli as cli
import robodesk_dataset.downstream as downstream

from .data_module import RobodeskDataModule
from .dataset import RepeatedDataset, RobodeskDataset, SizedDataset
from .domain import (
    DEFAULT_DOMAINS,
    DataDomain,
    DomainDesc,
    DomainType,
    PretrainedVisualAdditionalArgs,
    RobodeskAttributes,
    RobodeskImages,
    RobodeskPretrainedVisual,
    get_default_domains,
)
from .domain_alignment import get_aligned_datasets, get_alignment
from .pre_process import (
    separate_attr
)
from .version import __version__

PROJECT_DIR = Path(__file__).resolve().parent.parent

__all__ = [
    "cli",
    "downstream",
    "RobodeskDataModule",
    "RepeatedDataset",
    "RobodeskDataset",
    "SizedDataset",
    "DEFAULT_DOMAINS",
    "DataDomain",
    "DomainDesc",
    "DomainType",
    "PretrainedVisualAdditionalArgs",
    "RobodeskAttributes",
    "RobodeskImages",
    "RobodeskPretrainedVisual",
    "get_default_domains",
    "get_aligned_datasets",
    "get_alignment",
    "__version__",
    "PROJECT_DIR",
]
