import wandb
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Optional


class Logger(ABC):
    @abstractmethod
    def log(self, metrics: Dict[str, float], step: Optional[int] = None):
        pass


class LoggersContainer(Logger):
    def __init__(
            self,
            loggers: Optional[list[Logger]] = None
        ):
        self.loggers = loggers or []

    def log(self,
            metrics: Dict[str, float],
            step: Optional[int] =None,
            **kwargs,
        )->None:

        for logger in self.loggers:
            logger.log(metrics, step, **kwargs)
        
    def log_videos(
            self,
            name: str,
            images: np.ndarray,
            fps: int = 4,
            format: str = "mp4",
            step: Optional[int] =None,
        )->None:

        for logger in self.loggers:
            logger.log_videos(name, images, fps, format, step)
    
    def finish(self):
        for logger in self.loggers:
            logger.finish()


class WandbLogger:
    def __init__(
            self,
            project_name: str,
            config: dict,
        )->None:

        self.run = wandb.init(project=project_name, config=config)
    
    def log(self,
            metrics: Dict[str, float],
            step: Optional[int] =None,
            **kwargs
        )->None:
        wandb.log(metrics, step=step, **kwargs)
    
    def log_videos(
            self,
            name: str,
            images: np.ndarray,
            fps: int = 4,
            format: str = "mp4",
            step: Optional[int] =None,
        )->None:
        wandb.log({name: wandb.Video(images, fps=fps, format=format)}, step=step)
    
    def finish(self):
        wandb.finish()