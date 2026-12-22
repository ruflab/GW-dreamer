from shimmer_robodesk import PROJECT_DIR
from shimmer_robodesk.cli.train_v import train_visual_domain


import os
os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="1"


if __name__ == "__main__":
    train_visual_domain(PROJECT_DIR / "config")
