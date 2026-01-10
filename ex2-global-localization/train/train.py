import os
import wandb
import numpy as np
import yaml
import time
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.backends.cudnn as cudnn
from warmup_scheduler import GradualWarmupScheduler

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from DiffPF_train.models.diffpf.diffpf import DiffPF
from DiffPF_train.models.diffpf.CNN import SensorModel, CNN, build_encoder_maze
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from DiffPF_train.data.diffpf_dataset import DiffPF_Dataset
from DiffPF_train.training.train_eval_loop import train_eval_loop, load_model

def main(config):
    if torch.cuda.is_available():
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([str(x) for x in config["gpu_ids"]])
        print("Using cuda devices:", os.environ["CUDA_VISIBLE_DEVICES"])
    else:
        print("Using cpu")
    first_gpu_id = config["gpu_ids"][0]
    device = torch.device(f"cuda:{first_gpu_id}" if torch.cuda.is_available() else "cpu")

    if "seed" in config:
        np.random.seed(config["seed"])
        random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed(config["seed"])
        cudnn.deterministic = True

    cudnn.benchmark = True

    train_dataset = DiffPF_Dataset(
        data_folder=config["datasets"]["train_data_folder"],
        data_split_folder=config["datasets"]["train"],
        dataset_name=config["datasets"]["name"],
        image_size=config["image_size"],
        record_spacing=config["datasets"]["record_spacing"],
        len_traj_pred=config["len_traj_pred"],
        context_size=config["context_size"],
        context_type=config["context_type"],
        end_slack=config["datasets"]["end_slack"],
        normalize=config["normalize"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        drop_last=False,
        persistent_workers=True,
    )

    test_dataset = DiffPF_Dataset(
        data_folder=config["datasets"]["test_data_folder"],
        data_split_folder=config["datasets"]["test"],
        dataset_name=config["datasets"]["name"],
        image_size=config["image_size"],
        record_spacing=config["datasets"]["record_spacing"],
        len_traj_pred=config["len_traj_pred"],
        context_size=config["context_size"],
        context_type=config["context_type"],
        end_slack=config["datasets"]["end_slack"],
        normalize=config["normalize"],
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["eval_batch_size"],
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    vision_encoder = build_encoder_maze()
    if config["vision_encoder"] == "CNN":
        vision_encoder = CNN()

    noise_pred_net = ConditionalUnet1D(
        input_dim=3,
        global_cond_dim=config["encoding_size"] + config["prediction_size"] * config["particle_number"],
        down_dims=config["down_dims"],
        cond_predict_scale=config["cond_predict_scale"],
    )

    class state_extractor(nn.Module):
        def __init__(self, input_dim_high=128, input_dim_low=2, fused_dim=256):
            super(state_extractor, self).__init__()
            self.low_dim_to_high = nn.Linear(input_dim_low, input_dim_high)
            self.fusion_mlp = nn.Sequential(
                nn.Linear(input_dim_high * 2, fused_dim),
                nn.ReLU(),
                nn.Linear(fused_dim, fused_dim),
            )
        def forward(self, vector_high, vector_low):
            return torch.cat((vector_high, vector_low),dim=1)

    state_extractor = state_extractor()

    model = DiffPF(
        vision_encoder=vision_encoder,
        noise_pred_net=noise_pred_net,
        state_extractor=state_extractor
    )

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config["num_diffusion_iters"],
        beta_schedule='squaredcos_cap_v2',
        clip_sample=True,
        prediction_type='epsilon'
    )

    lr = float(config["lr"])
    config["optimizer"] = config["optimizer"].lower()
    if config["optimizer"] == "adamw":
        optimizer = AdamW(model.parameters(), lr=lr)

    scheduler = None
    if config["scheduler"] is not None:
        config["scheduler"] = config["scheduler"].lower()
        if config["scheduler"] == "cosine":
            print("Using cosine annealing with T_max", config["epochs"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config["epochs"]
            )
        if config["warmup"]:
            print("Using warmup scheduler")
            scheduler = GradualWarmupScheduler(
                optimizer,
                multiplier=1,
                total_epoch=config["warmup_epochs"],
                after_scheduler=scheduler,
            )

    current_epoch = 0
    if "load_run" in config:
        load_project_folder = os.path.join("logs", config["load_run"])
        print("Loading model from ", load_project_folder)
        latest_path = os.path.join(load_project_folder, "latest.pth")
        latest_checkpoint = torch.load(latest_path)  # f"cuda:{}" if torch.cuda.is_available() else "cpu")
        load_model(model, latest_checkpoint)
        if "epoch" in latest_checkpoint:
            current_epoch = latest_checkpoint["epoch"] + 1

    model = model.to(device)

    train_eval_loop(
        config = config,
        train_model=config["train"],
        model=model,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        noise_scheduler=noise_scheduler,
        train_loader=train_loader,
        test_dataloader=test_loader,
        epochs=config["epochs"],
        device=device,
        project_folder=config["project_folder"],
        training_setting=config["training_setting"],
        print_log_freq=config["print_log_freq"],
        wandb_log_freq=config["wandb_log_freq"],
        current_epoch=current_epoch,
        use_wandb=config["use_wandb"],
        eval_freq=config["eval_freq"]
    )

    print("FINISHED TRAINING")


def train_with_config(config_route):
    wandb.finish()
    with open(config_route, "r") as f:
        user_config = yaml.safe_load(f)
    config = user_config
    config["run_name"] += "_" + time.strftime("%Y_%m_%d_%H_%M_%S")
    config["project_folder"] = os.path.join("logs", config["project_name"], config["run_name"])
    os.makedirs(config["project_folder"], exist_ok=True)
    if config.get("use_wandb", False):
        wandb.login()
        wandb.init(
            project=config["project_name"],
            settings=wandb.Settings(start_method="fork"),
        )
        wandb.save(config_route, policy="now")
        wandb.run.name = config["run_name"]
        if wandb.run:
            wandb.config.update(config, allow_val_change=True)
    print(f"Starting training with config: {config_route}")
    main(config)

if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    config_file = "config/nav01_step1.yaml"
    train_with_config(config_file)
    print("Training completed!")

