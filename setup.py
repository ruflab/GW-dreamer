from pathlib import Path
from setuptools import setup

shimmer_robodesk_path: str = (Path(__file__).parent / "packages/shimmer-robodesk").as_uri()
robodesk_dataset_path: str = (Path(__file__).parent / "packages/robodesk-dataset").as_uri()
shimmer_path: str = (Path(__file__).parent / "packages/shimmer").as_uri()
shimmer_ssd_path: str = (Path(__file__).parent / "packages/shimmer-ssd").as_uri()
rl_simple_shapes_path: str = (Path(__file__).parent / "packages/rl-simple-shapes").as_uri()
robodesk_path: str = (Path(__file__).parent / "packages/robodesk").as_uri()


setup(
    install_requires=[
        "torch",
        "wandb[media]",
        "einops",
        "gymnasium==1.1.1",
        "metaworld==3.0.0",
        "mujoco==3.3.3",
        "dm-control==1.0.31",
        "stable-baselines3==2.6.0",
        f"shimmer-robodesk @ {shimmer_robodesk_path}",
        f"robodesk-dataset @ {robodesk_dataset_path}",
        f"shimmer @ {shimmer_path}",
        f"shimmer-ssd @ {shimmer_ssd_path}",
        f"RL_Simple_Shapes @ {rl_simple_shapes_path}",
        f"robodesk @ {robodesk_path}",
    ],
)
