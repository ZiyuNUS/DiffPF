import wandb
import os

from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torchvision import transforms

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel

import importlib

def dynamic_import(train_module_path):
    module = importlib.import_module(train_module_path)
    return module.train_diffpf, module.evaluate_diffpf

def train_eval_loop(
        config,
        train_model: bool,
        model: nn.Module,
        optimizer: Adam,
        lr_scheduler: torch.optim.lr_scheduler._LRScheduler,
        noise_scheduler: DDPMScheduler,
        train_loader: DataLoader,
        test_dataloader: DataLoader,
        epochs: int,
        device: torch.device,
        project_folder: str,
        training_setting: str,
        print_log_freq: int = 100,
        wandb_log_freq: int = 10,
        current_epoch: int = 0,
        use_wandb: bool = True,
        eval_freq: int = 1,
):
    latest_path = os.path.join(project_folder, f"latest.pth")
    ema_model = EMAModel(model=model, power=0.75)

    train_module_path = f"DiffPF_train.training.train_{training_setting}"  # 直接用字符串
    train_diffpf, evaluate_diffpf = dynamic_import(train_module_path)

    for epoch in range(current_epoch, current_epoch + epochs):
        if train_model:
            print(
                f"Start ViNT DP Training Epoch {epoch}/{current_epoch + epochs - 1}"
            )
            train_diffpf(
                config=config,
                model=model,
                ema_model=ema_model,
                optimizer=optimizer,
                dataloader=train_loader,
                device=device,
                noise_scheduler=noise_scheduler,
                print_log_freq=print_log_freq,
                wandb_log_freq=wandb_log_freq,
                use_wandb=use_wandb,
            )
            lr_scheduler.step()

        numbered_path = os.path.join(project_folder, f"ema_{epoch}.pth")
        torch.save(ema_model.averaged_model.state_dict(), numbered_path)
        numbered_path = os.path.join(project_folder, f"ema_latest.pth")
        print(f"Saved EMA model to {numbered_path}")

        numbered_path = os.path.join(project_folder, f"{epoch}.pth")
        torch.save(model.state_dict(), numbered_path)
        torch.save(model.state_dict(), latest_path)
        print(f"Saved model to {numbered_path}")

        if (epoch + 1) % eval_freq == 0:
            loader = test_dataloader
            evaluate_diffpf(
                config=config,
                eval_type='maze',
                ema_model=ema_model,
                dataloader=loader,
                device=device,
                noise_scheduler=noise_scheduler,
                epoch=epoch,
                print_log_freq=print_log_freq,
                wandb_log_freq=wandb_log_freq,
                use_wandb=use_wandb,
            )
        if use_wandb:
            wandb.log({
                "lr": optimizer.param_groups[0]["lr"],
            }, commit=False)

        if lr_scheduler is not None:
            lr_scheduler.step()
        if use_wandb:
            wandb.log({}, commit=False)
            wandb.log({
                "lr": optimizer.param_groups[0]["lr"],
            }, commit=False)
    if use_wandb:
        wandb.log({})


def load_model(model, checkpoint: dict) -> None:
    """Load model from checkpoint."""
    state_dict = checkpoint
    model.load_state_dict(state_dict, strict=False)
