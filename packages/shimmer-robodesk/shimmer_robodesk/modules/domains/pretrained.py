from collections.abc import Mapping, Sequence
from pathlib import Path

from shimmer import DomainModule, GWDecoder, GWEncoder
from torch.nn import Linear, Module

from shimmer_robodesk import PROJECT_DIR
from shimmer_robodesk.ckpt_migrations import (
    migrate_model,
)
from shimmer_robodesk.config import DomainModuleVariant, LoadedDomainConfig
from shimmer_robodesk.errors import ConfigurationError
from shimmer_robodesk.modules.domains.attribute import (
    AttributeDomainModule,
    RawAttributeDomainModule,
)
from shimmer_robodesk.modules.domains.visual import (
    DinoV2DomainModule,
    VisualDomainModule,
    VisualLatentDomainModule,
)


def load_pretrained_module(domain: LoadedDomainConfig) -> DomainModule:
    domain_checkpoint = Path(domain.checkpoint_path)
    module: DomainModule
    match domain.domain_type:
        case DomainModuleVariant.v:
            migrate_model(
                domain_checkpoint,
                PROJECT_DIR / "shimmer_robodesk" / "migrations" / "visual_mod",
            )
            module = VisualDomainModule.load_from_checkpoint(
                domain_checkpoint, **domain.args
            )

        case DomainModuleVariant.v_latents:
            migrate_model(
                domain_checkpoint,
                PROJECT_DIR / "shimmer_robodesk" / "migrations" / "visual_mod",
            )
            v_module = VisualDomainModule.load_from_checkpoint(
                domain_checkpoint, **domain.args
            )
            module = VisualLatentDomainModule(v_module)

        case DomainModuleVariant.v_dinov2:
            module = DinoV2DomainModule(domain.args.get("latent", 384))

        case DomainModuleVariant.attr:
            migrate_model(
                domain_checkpoint,
                PROJECT_DIR / "shimmer_robodesk" / "migrations" / "attr_mod",
            )
            module = AttributeDomainModule.load_from_checkpoint(
                domain_checkpoint, **domain.args
            )
        case DomainModuleVariant.raw_attr:
            module = RawAttributeDomainModule(domain.args["latent"])

        case _:
            raise ConfigurationError(f"Unknown domain type {domain.domain_type.name}")
    return module


def get_from_dict_or_val(
    val: int | Mapping[DomainModuleVariant, int], key: DomainModuleVariant, log: str
) -> int:
    """
    If val is int, return val, otherwise return val[key]
    """
    if isinstance(val, int):
        return val

    assert key in val, f"{key} should be defined in {log}."
    return val[key]


def load_pretrained_domain(
    domain: LoadedDomainConfig,
    workspace_dim: int,
    encoders_hidden_dim: int | Mapping[DomainModuleVariant, int],
    encoders_n_layers: int | Mapping[DomainModuleVariant, int],
    decoders_hidden_dim: int | Mapping[DomainModuleVariant, int],
    decoders_n_layers: int | Mapping[DomainModuleVariant, int],
    is_linear: bool = False,
    bias: bool = False,
) -> tuple[DomainModule, Module, Module]:
    module = load_pretrained_module(domain)
    encoder_hidden_dim = get_from_dict_or_val(
        encoders_hidden_dim, domain.domain_type, "global_workspace.encoders.hidden_dim"
    )
    decoder_hidden_dim = get_from_dict_or_val(
        decoders_hidden_dim, domain.domain_type, "global_workspace.decoders.hidden_dim"
    )

    encoder_n_layers = get_from_dict_or_val(
        encoders_n_layers, domain.domain_type, "global_workspace.encoder.n_layers"
    )

    decoder_n_layers = get_from_dict_or_val(
        decoders_n_layers, domain.domain_type, "global_workspace.decoders.n_layers"
    )

    gw_encoder: Module
    gw_decoder: Module
    if is_linear:
        gw_encoder = Linear(module.latent_dim, workspace_dim, bias=bias)
        gw_decoder = Linear(workspace_dim, module.latent_dim, bias=bias)
    else:
        gw_encoder = GWEncoder(
            module.latent_dim, encoder_hidden_dim, workspace_dim, encoder_n_layers
        )
        gw_decoder = GWDecoder(
            workspace_dim, decoder_hidden_dim, module.latent_dim, decoder_n_layers
        )

    return module, gw_encoder, gw_decoder


def load_pretrained_domains(
    domains: Sequence[LoadedDomainConfig],
    workspace_dim: int,
    encoders_hidden_dim: int | Mapping[DomainModuleVariant, int],
    encoders_n_layers: int | Mapping[DomainModuleVariant, int],
    decoders_hidden_dim: int | Mapping[DomainModuleVariant, int],
    decoders_n_layers: int | Mapping[DomainModuleVariant, int],
    is_linear: bool = False,
    bias: bool = False,
) -> tuple[dict[str, DomainModule], dict[str, Module], dict[str, Module]]:
    modules: dict[str, DomainModule] = {}
    gw_encoders: dict[str, Module] = {}
    gw_decoders: dict[str, Module] = {}
    for domain in domains:
        if domain.domain_type.kind.value.kind in modules:
            raise ConfigurationError("Cannot load multiple domains of the same kind.")
        model, encoder, decoder = load_pretrained_domain(
            domain,
            workspace_dim,
            encoders_hidden_dim,
            encoders_n_layers,
            decoders_hidden_dim,
            decoders_n_layers,
            is_linear,
            bias,
        )
        modules[domain.domain_type.kind.value.kind] = model
        gw_encoders[domain.domain_type.kind.value.kind] = encoder
        gw_decoders[domain.domain_type.kind.value.kind] = decoder
    return modules, gw_encoders, gw_decoders
