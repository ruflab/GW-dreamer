import pprint
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self

from cfg_tools import ParsedModel, load_config_files
from cfg_tools.utils import validate_and_fill_missing
from pydantic import (
    BaseModel,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
from shimmer import __version__
from shimmer.version import __version__ as shimmer_version
from typing_extensions import TypedDict

from shimmer_robodesk import PROJECT_DIR
from shimmer_robodesk.config import DomainModuleVariant


class Logging(BaseModel):
    # List of medias (images/text) that will be logged.
    # The list is defined in individual train config (e.g. train_v.yaml, train_gw.yaml)
    filter_images: Sequence[str] | None = None
    log_train_medias_every_n_epochs: int | None = 10
    log_val_medias_every_n_epochs: int | None = 10


class Slurm(BaseModel):
    """
    Slurm config for https://github.com/bdvllrs/auto-sbatch
    """

    script: str
    run_workdir: str
    python_env: str
    command: str

    pre_modules: Sequence[str] = []
    run_modules: Sequence[str] = []
    args: Mapping[str, Any] = {}

    grid_search: Mapping[str, Sequence[Any]] | None = None
    grid_search_exclude: Sequence[Mapping[str, Any]] | None = None


class Optim(BaseModel):
    """
    Optimizer config
    """

    # learning rate (max learning rate when using with the default OneCycle
    # learning rate scheduler)
    # see https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html#torch.optim.lr_scheduler.OneCycleLR)
    # for information about the other config values
    lr: float = 5e-3
    max_lr: float = 5e-3
    start_lr: float = 5e-4
    end_lr: float = 5e-4
    pct_start: float = 0.2
    weight_decay: float = 1e-5


class Training(BaseModel):
    """
    Training related config.
    As these config depend on what you are training,
    they are defined in the script related yaml files (e.g. `train_v.yaml`,
    `train_gw.yaml`).
    """

    batch_size: int = 2056
    num_workers: int = 16
    devices: int = 1  # num of devices (gpus) to use
    accelerator: str = "gpu"

    # see https://lightning.ai/docs/pytorch/stable/common/trainer.html#fast-dev-run
    fast_dev_run: bool = False
    # number of training steps
    max_steps: int = 200_000
    enable_progress_bar: bool = True

    # see https://lightning.ai/docs/pytorch/stable/common/trainer.html#precision
    # you may want to set to "16-mixed" if your gpu allows mixed precision
    precision: Any = 32
    # see https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch-set-float32-matmul-precision
    # you may want to decrease to "medium"
    float32_matmul_precision: str = "highest"

    # Optimizer config
    optim: Optim = Optim()


class ExploreVAE(BaseModel):
    # the VAE checkpoint to use
    checkpoint: str
    num_samples: int = 9
    range_start: int = -3
    range_end: int = 3
    wandb_name: str | None = None


class ExploreGW(BaseModel):
    checkpoint: str  # The GW checkpoint to use
    domain: str
    num_samples: int = 9
    range_start: int = -3
    range_end: int = 3
    wandb_name: str | None = None


class Visualization(BaseModel):
    # when exploring a vae
    explore_vae: ExploreVAE
    # when exploring the GW
    explore_gw: ExploreGW


class WanDB(BaseModel):
    enabled: bool = False
    # where to save the logs
    save_dir: str = ""
    # the "entity/project" values of your wandb project
    project: str = ""
    entity: str = ""
    # see https://docs.wandb.ai/ref/python/init/
    reinit: bool = False


class Dataset(BaseModel):
    """
    Simple shapes dataset infos
    """

    # Path to the dataset obtainable on https://github.com/ruflab/simple-shapes-dataset
    path: Path


class VisualModule(BaseModel):
    """
    Config for the visual domain module
    """

    num_channels: int = 3  # num channels of image to configure the VAE
    ae_dim: int = 256  # AE hidden dim
    latent_dim: int = 8  # latent dim of the VAE
    beta: float = 0.1  # beta for betaVAE

    # Whether the model is color blind.
    # It adds a transform on the dataset that averages all color channels.
    # NOTE: this only works when using the "v" domain and not "v_latents" where
    # visual latent representations are already extracted. In that case, use a different
    # presaved-path in `domain_args`.
    color_blind: bool = False


class AttributeModule(BaseModel):
    """
    Config for the attribute domain module
    """

    latent_dim: int = 10  # latent dim of the VAE
    hidden_dim: int = 64  # hidden dim of the AE (encoders and decoders)
    beta: float = 0.05  # for betaVAE
    coef_categories: float = 1
    coef_attributes: float = 1

    # Whether to remove rotation information from the attribute.
    nullify_rotation: bool = False


class TextModule(BaseModel):
    """
    Config for the text domain module
    """

    # which file to load for text
    # The file generated with `shapesd create` is "latent"
    # If you use an older version (like if you downloaded directly the dataset) it
    # should be "bert-base-uncased"
    latent_filename: str = "latent"
    # path to the vocab file
    vocab_path: str = str((PROJECT_DIR / "tokenizer/vocab.json").resolve())
    # path to the merge path
    merges_path: str = str((PROJECT_DIR / "tokenizer/merges.txt").resolve())
    # max sequence length of text sequence
    seq_length: int = 64
    vocab_size: int = 822

    # VAE configuration
    latent_dim: int = 64
    hidden_dim: int = 256
    beta: float = 0.1


class DomainModules(BaseModel):
    visual: VisualModule = VisualModule()
    attribute: AttributeModule = AttributeModule()
    text: TextModule = TextModule()


class EncodersConfig(BaseModel):
    """
    Encoder architecture config
    """

    hidden_dim: int | Mapping[DomainModuleVariant, int] = 32

    # The model will have an extra linear before and after the n_layers
    # Hence the total will be `2 + n_layers`
    n_layers: int | Mapping[DomainModuleVariant, int] = 3


class LoadedDomainConfig(BaseModel):
    """
    Domain params for the active domains of the run
    """

    # path to the pretrained module
    checkpoint_path: Path
    # domain to select
    domain_type: DomainModuleVariant
    # domain module specific arguments
    args: Mapping[str, Any] = {}


class DomainProportion(BaseModel):
    """
    Deprecated, DomainProportionT will be used instead.
    """

    # proportion for some domains
    # should be in [0, 1]
    proportion: float
    # list of domains the proportion is associated to
    # e.g. if domains: ["v", "t"], then it gives the prop of paired v, t data
    domains: Sequence[str]


class DomainProportionT(TypedDict):
    """This replaces `DomainProportion` in future config."""

    # proportion for some domains
    # should be in [0, 1]
    proportion: float
    # list of domains the proportion is associated to
    # e.g. if domains: ["v", "t"], then it gives the prop of paired v, t data
    domains: Sequence[str]


class GlobalWorkspace(BaseModel):
    # latent dim of the GW
    latent_dim: int = 12
    # whether to use the fusion GW
    use_fusion_model: bool = False
    # softmax temp for the Softmax distruted selection used by the fusion model
    selection_temperature: float = 0.2
    # whether to learn the logit scale of the contrastive loss like in the clip paper
    learn_logit_scale: bool = False
    # whether to use the VSEPP (https://github.com/fartashf/vsepp) contrastive loss
    # with associated params
    vsepp_contrastive_loss: bool = False
    vsepp_margin: float = 0.2
    vsepp_measure: Literal["cosine", "order"] = "cosine"
    vsepp_max_violation: bool = True
    # whether to use linear encoders and decoders for the GW
    linear_domains: bool = False
    # whether to use bias when using linear encoders and decoders
    linear_domains_use_bias: bool = False
    # encoder architecture config
    encoders: EncodersConfig = EncodersConfig()
    # decoder architecture config
    decoders: EncodersConfig = EncodersConfig()
    # coefs of each loss. The total loss is computed using the given values and coefs
    # you can select any available loss generated by the loss functions
    loss_coefficients: Mapping[str, float] = {
        "cycles": 1.0,
        "demi_cycles": 1.0,
        "translations": 1.0,
        "contrastives": 0.01,
        "fused": 1.0,
    }
    # checkpoint of the GW for downstream, visualization tasks, or migrations
    checkpoint: Path | None = None
    # deprecated, use Config.domain_data_args instead
    domain_args: Mapping[str, Mapping[str, Any]] | None = Field(
        default=None, deprecated="Use `config.domain_data_args` instead."
    )
    # deprecated, use Config.domains instead
    domains: Sequence[LoadedDomainConfig] | None = Field(
        default=None, deprecated="Use `config.domains` instead."
    )
    # deprecated, use Config.domain_proportions instead
    domain_proportions: Sequence[DomainProportion] | None = Field(
        default=None, deprecated="Use `config.domain_proportions` instead."
    )


class ShimmerConfigInfo(BaseModel):
    """
    Some shimmer related config
    """

    # version of shimmer used
    version: str = shimmer_version
    # whether started in debug mode
    debug: bool = False
    # params that were passed through CLI
    cli: Any = {}


class Shimmer(BaseModel):
    #dataset path
    dataset: Dataset | None = None
    # Training config
    training: Training | None = None
    # Logging configuration
    logging: Logging = Logging()
    # Add a title to your wandb run
    title: str | None = Field(None, alias="t")
    # Add a description to your run
    desc: str | None = Field(None, alias="d")
    # Config of the different domain modules
    domain_modules: DomainModules = DomainModules()
    # Domain params for the active domains of the run
    domains: Sequence[LoadedDomainConfig] = []
    # proportion of each domain in the dataset relative to the size of the dataset
    domain_proportions: Mapping[frozenset[str], float] = {}
    # data related args used by the dataloader
    domain_data_args: Mapping[str, Mapping[str, Any]] = {}
    # Global workspace configuration
    global_workspace: GlobalWorkspace = GlobalWorkspace()
    # Config used during visualization
    visualization: Visualization | None = None
    # Slurm config when startig on a cluster
    slurm: Slurm | None = None

    @field_validator("domain_proportions", mode="before")
    @classmethod
    def domain_proportion_validator(
        cls, value: Sequence[DomainProportionT] | Mapping[frozenset[str], float]
    ) -> Mapping[frozenset[str], float]:
        """
        Replace the format:
        ```
        - domains: ["v"]
          proportion: 1.0
        ```
        in the yaml file into a Mapping[frozenset[str], float]
        """
        if isinstance(value, Mapping):
            return value
        else:
            return {frozenset(item["domains"]): item["proportion"] for item in value}

    @field_serializer("domain_proportions")
    def serialize_domain_proportions(
        self, domain_proportions: Mapping[frozenset[str], float], _info
    ) -> list[DomainProportionT]:
        return [
            {"domains": list(domains), "proportion": proportion}
            for domains, proportion in domain_proportions.items()
        ]

    @model_validator(mode="after")
    def check_selected_domains_have_non_null_proportion(self) -> Self:
        for domain in self.domains:
            domain_base_name = domain.domain_type.kind.value.base
            group = frozenset([domain_base_name])
            if self.domain_proportions.get(group, 0) <= 0:
                raise ValueError(
                    "Selected domains in `domains` should have a non-zero "
                    "proportion in `domain_proportions` "
                    f"but '{domain_base_name}' is not part of `domain_proportions`."
                )
        return self


class Dynamic(BaseModel):
    deter: int =  1024
    hidden: int = 512
    gru: str = 'gru'
    act_size: int = 7


class Rew(BaseModel):
    dist: str = 'twohot'
    inputs: list = ['deter', 'gw']
    out_dim: int = 255
    layers: int = 2
    units: int = 256


class Cont(BaseModel):
    dist: str = 'binary'
    inputs: list = ['deter', 'gw']
    out_dim: int = 1
    layers: int = 2
    units: int = 256


class WorldModel(BaseModel):
    gw_linear: bool = False
    dynamic: Dynamic = Dynamic()
    rew: Rew = Rew()
    cont: Cont = Cont()


class Actor(BaseModel):
    unimix_ratio: float = 0.01
    out_dim: int = 7
    act_dist_disc: str = 'onehot'
    act_dist_cont: str = 'normal'


class Critic(BaseModel):
    dist: str = 'twohot'
    out_dim: int = 255

class ActorCritic(BaseModel):
    layers: int = 3
    units: int = 512
    inputs: list = ['deter', 'gw']
    actor: Actor = Actor()
    critic: Critic = Critic()


class Architecture(BaseModel):
    
    world_model: WorldModel = WorldModel()
    actor_critic: ActorCritic = ActorCritic()

    imag_len: int = 20

    use_amp: bool = True
    
    boundaries: bool | None = None
    rot_coef: float | None = 10.
    rew_coef: float =  1.
    unimix_ratio: float =  0.001


class LRDreamer(BaseModel):
    actor: float = 3e-4
    critic: float = 3e-4
    wm: float = 1e-3
    gw: float = 1e-3


class SchedulerDreamer(BaseModel):
    start: float = 1e-4
    max: float = 1e-4
    min: float = 1e-4


class DreamerTraining(BaseModel):
    train_wm: bool = True
    train_cont: bool = False
    expl_until: int = 200_000
    entropy_reg: float = 0.0001
    nb_train_first: int = 100
    lr: float = 3e-4
    lrs: LRDreamer = LRDreamer()
    gw_lr_scheduler: SchedulerDreamer = SchedulerDreamer()
    train_gw: bool = False

    rdm_data_size: int = 5_000
    buffer_size: int = 5e4
    n_env_steps_btwn_train: int = 16
    nb_total_env_steps: int = 1_500_000
    nb_agt_steps: int = 1
    batch_size: int = 32
    sequence_length: int = 128
    eval_every: int = 100_000
    log_img_every: int = 5_000
    optimizer: str = 'adam'


class Dreamer(BaseModel):
    # Dreamer Architecture Configuration
    actor_dist_disc: str = 'onehot'
    actor_dist_cont: str = 'normal'
    imag_length: int = 16
    horizon: int = 333
    return_lambda: float = 0.99
    return_lambda_replay: float = 0.98
    actent: float = 3e-4
    slowreg: float = 1.0
    discount: float = 0.99
    gru: str = 'gru'
    train_gw: bool = False
    loss_scales: Mapping[str, float] = {
        'recon': 1.0,
        'reward': 1.0,
        'cont': 1.0,
        'actor': 1.0,
        'critic': 1.0,
        'replay_critic': 0.3
    }

    model: Architecture = Architecture()
    # Training Parameters Dreamer Configuration
    training: DreamerTraining = DreamerTraining()


class Config(ParsedModel):
    seed: int = 0  # training seed
    ood_seed: int | None = None  # Out of distribution seed
    # Simulation environment, and its task (Robodesk task, or Meta-World env name)
    env: Literal["robodesk", "metaworld"] = "robodesk"
    task: str
    default_root_dir: Path = (
        Path("./checkpoints")  # Path where to save and load logs and checkpoints
    )
    # Wandb configuration
    wandb: WanDB = WanDB()
    # Device to use
    device: str = 'cuda'
    # Shimmer Configuration
    shimmer: Shimmer = Shimmer()
    # Dreamer Configuration
    dreamer: Dreamer = Dreamer()
    
    __shimmer__: ShimmerConfigInfo = ShimmerConfigInfo()


def use_deprecated_vals(config: Config) -> Config:
    # use deprecated values
    if config.shimmer.global_workspace.domain_args is not None:
        config.shimmer.domain_data_args = config.shimmer.global_workspace.domain_args
        warnings.warn(
            "Deprecated `config.global_workspace.domain_args`, "
            "use `config.domain_data_args` instead",
            DeprecationWarning,
            stacklevel=2,
        )
    if config.shimmer.global_workspace.domains is not None:
        config.shimmer.domains = config.shimmer.global_workspace.domains
        warnings.warn(
            "Deprecated `config.global_workspace.domains`, "
            "use `config.domains` instead",
            DeprecationWarning,
            stacklevel=2,
        )
    if config.shimmer.global_workspace.domain_proportions is not None:
        config.shimmer.domain_proportions = {
            frozenset(item.domains): item.proportion
            for item in config.shimmer.global_workspace.domain_proportions
        }

        warnings.warn(
            "Deprecated `config.global_workspace.domain_proportions`, "
            "use `config.domain_proportions` instead",
            DeprecationWarning,
            stacklevel=2,
        )
    return config


def load_config(
    path: str | Path,
    load_files: list[str] | None = None,
    use_cli: bool = True,
    debug_mode: bool = False,
    argv: list[str] | None = None,
    log_config: bool = False,
) -> Config:
    path = Path(path)
    conf_files = []
    if load_files is not None:
        conf_files.extend(load_files)
    if (path / "main.yaml").exists():
        conf_files.append("main.yaml")
    if (path / "local.yaml").exists():
        conf_files.append("local.yaml")

    if debug_mode and (path / "debug.yaml").exists():
        conf_files.append("debug.yaml")

    config_dict, cli_config = load_config_files(path, conf_files, use_cli, argv)

    config_dict.update(
        {
            "__shimmer__": {
                "version": __version__,
                "debug": debug_mode,
                "cli": cli_config,
            }
        }
    )

    conf = use_deprecated_vals(
        validate_and_fill_missing(config_dict, Config, path, "local.yaml")
    )
    if log_config:
        print("Loaded config:")
        pprint.pp(dict(conf))
    return conf
