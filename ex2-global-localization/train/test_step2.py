import tqdm
import itertools
from diffusers.training_utils import EMAModel
import os
import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
import matplotlib.pyplot as plt
from DiffPF_train.models.diffpf.diffpf import DiffPF
from DiffPF_train.models.diffpf.CNN import SensorModel, build_encoder_maze
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from DiffPF_train.data.diffpf_dataset import DiffPF_Dataset
from data_process import plot_maze
import time

with open(os.path.join(os.path.dirname(__file__), "/home/xxxx/diffusion_model/state_estimation_vio/train/vint_train/data/data_config.yaml"), "r") as f:
    data_config = yaml.safe_load(f)
ACTION_STATS = {}
for key in data_config['state_stats']:
    ACTION_STATS[key] = np.array(data_config['state_stats'][key])
i = 0
total_loss = []
total_loss_angle = []

def plot_trajectory(visualize_gt, visualize_pc, task, arrow_scale=20, ax_map=None):
    ax_map.clear()
    ax_map.set_aspect('equal')
    # ax_map.set_title("Trajectory")

    plot_maze(task, ax=ax_map)

    ax_map.plot(visualize_pc[:, 0], visualize_pc[:, 1], 'bo', markersize=4)
    ax_map.plot(visualize_gt[0], visualize_gt[1], 'ro', markersize=4)

    dx = np.cos(visualize_pc[:, 2]) * arrow_scale
    dy = np.sin(visualize_pc[:, 2]) * arrow_scale
    ax_map.quiver(visualize_pc[:, 0], visualize_pc[:, 1], dx, dy, angles='xy', scale_units='xy', scale=0.2,
                  color='blue', width=0.01)

    mean_pos = visualize_pc[:, :2].mean(dim=0).cpu().numpy()
    mean_theta = torch.atan2(
        torch.sin(visualize_pc[:, 2]).mean(),
        torch.cos(visualize_pc[:, 2]).mean()
    ).item()
    ax_map.plot(mean_pos[0], mean_pos[1], 'go', markersize=6)
    dx_mean = np.cos(mean_theta) * arrow_scale
    dy_mean = np.sin(mean_theta) * arrow_scale
    ax_map.quiver(mean_pos[0], mean_pos[1], dx_mean, dy_mean, angles='xy', scale_units='xy', scale=0.2, color='green', width=0.015)

    gt_theta = visualize_gt[2]
    dx_gt = np.cos(gt_theta) * arrow_scale
    dy_gt = np.sin(gt_theta) * arrow_scale
    ax_map.quiver(visualize_gt[0], visualize_gt[1], dx_gt, dy_gt, angles='xy', scale_units='xy', scale=0.2, color='red', width=0.015)


def _compute_losses_diffpf(estimated_state,ground_truth,i,):
    estimated_state = estimated_state[:, 1, :].cpu().detach().numpy()
    ground_truth = ground_truth[:, 1, :3].cpu().detach().numpy()
    rmse_xy = np.sqrt(np.mean((ground_truth[:, :2] - estimated_state[:, :2]) ** 2))
    rmse_theta = np.sqrt(np.mean((ground_truth[:, 2] - estimated_state[:, 2]) ** 2))
    if i==98 and rmse_xy>0:
        np.save(f"debug_est.npy", (ground_truth[:, :2] - estimated_state[:, :2]) ** 2)
    results = {"gc_action_loss_pos": rmse_xy,
               "gc_action_loss_ang": rmse_theta, }
    return results

def wrap_angle(angle):
    return ((angle - np.pi) % (2 * np.pi)) - np.pi

def normalize_noise(data, stats):
    min_tensor = torch.tensor(stats['min'], device=data.device, dtype=data.dtype)
    max_tensor = torch.tensor(stats['max'], device=data.device, dtype=data.dtype)
    ndata = data / (max_tensor - min_tensor)
    ndata = ndata * 2
    return ndata

def predict_next_pose(dataloader, ground_truth, last_pos, particles, use_body_frame=True, noise=None):
    x0, y0, th0 = torch.unbind(last_pos[:, 1, :], dim=-1)
    x1, y1, th1 = torch.unbind(ground_truth[:, 1, :], dim=-1)
    x_p, y_p, th_p = torch.unbind(particles[:, 1, :], dim=-1)

    dx = x1 - x0
    dy = y1 - y0
    dth= wrap_angle(th1 - th0)

    if use_body_frame:
        du =  torch.cos(th0)*dx + torch.sin(th0)*dy
        dv =  torch.sin(th0)*dx - torch.cos(th0)*dy

        dx =  torch.cos(th_p)*du + torch.sin(th_p)*dv
        dy =  torch.sin(th_p)*du - torch.cos(th_p)*dv

    if noise is not False:
        stds = torch.tensor([10.0, 10.0, 0.1], device=dx.device)
        # stds = torch.tensor([15.0, 15.0, 0.1], device=dx.device)
        noise = torch.randn(dx.shape[0], 3).to(dx.device) * stds
        noise = normalize_noise(noise, dataloader.dataset.data_config['state_stats'])

        dx += noise[:, 0]
        dy += noise[:, 1]
        dth += noise[:, 2]

    x2 = x_p + dx
    y2 = y_p + dy
    th2 = wrap_angle(th_p + dth)

    pred = torch.stack((x2, y2, th2), dim=-1)
    pred = pred.reshape(100, 20, 3)
    pred = pred.reshape(100, -1)
    pred = pred.repeat_interleave(20, dim=0)
    return pred

def evaluate_diffpf(
        eval_type: str,
        visualize,
        ema_model: EMAModel,
        dataloader: DataLoader,
        device: torch.device,
        noise_scheduler: DDPMScheduler,
        epoch: int,
):
    ema_model = ema_model.averaged_model.to(device)
    ema_model.eval()

    num_batches = len(dataloader)
    total_test_loss_pos = 0
    total_test_loss_ang = 0

    plt.ion()
    fig, (ax_img, ax_map) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 2]})

    with tqdm.tqdm(
            itertools.islice(dataloader, num_batches),
            total=num_batches,
            dynamic_ncols=True,
            desc=f"Evaluating {eval_type} for epoch {epoch}",
            leave=False) as tepoch:
        for i, data in enumerate(tepoch):
            (
                obs_image,
                ground_truth,
            ) = data
            a1=time.time()
            B = obs_image.shape[0]

            last_pos = ground_truth[:, :, 3:6]
            last_pos = normalize_data(last_pos, dataloader.dataset.data_config['state_stats']).to(device)
            last_pos = last_pos.repeat_interleave(config['particle_number'], dim=0)
            ground_truth = ground_truth[:, :, :3]
            ground_truth = normalize_data(ground_truth, dataloader.dataset.data_config['state_stats']).to(device)
            ground_truth = ground_truth.repeat_interleave(config['particle_number'], dim=0)

            obs_images = torch.split(obs_image, 3, dim=1)
            batch_obs_images = torch.cat(obs_images, dim=1).to(device)
            batch_obs_images = batch_obs_images.repeat_interleave(config['particle_number'], dim=0)
            image_features = ema_model("vision_encoder", obs_img=batch_obs_images)

            if i % 99 == 0:
                particles = torch.zeros(B, config['prediction_size'] * config['particle_number']).to(device)
                particles = particles.repeat_interleave(config['particle_number'], dim=0)
                obs_cond = ema_model("state_extractor", obs_img=image_features, state_vector=particles)
            else:
                particles = torch.load('test_particles.pt').to(device)
                predict_particles = predict_next_pose(dataloader,ground_truth, last_pos, particles, use_body_frame=True,
                                                      noise=True)
                obs_cond = ema_model("state_extractor", obs_img=image_features, state_vector=predict_particles)

            re_particles = model_output(ema_model, noise_scheduler, obs_cond,
                                        pred_horizon=4, action_dim=3, device=device)
            b1=time.time()
            # print(b1-a1)
            torch.save(re_particles, 'test_particles.pt')

            ground_truth = ground_truth.reshape(B, config['particle_number'], 4, 3)
            re_particles = re_particles.reshape(B, config['particle_number'], 4, 3)

            if visualize:
                pick = 1
                visualize_gt = ground_truth[pick, :, 1, :].mean(dim=0)
                visualize_pc = re_particles[pick, :, 1, :]
                visualize_gt = unnormalize_data(visualize_gt, dataloader.dataset.data_config['state_stats']).to(device)
                visualize_pc = unnormalize_data(visualize_pc, dataloader.dataset.data_config['state_stats']).to(device)
                img_tensor = obs_image[pick, :, :, :]
                img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
                ax_img.clear()
                ax_img.imshow(img_np)
                # ax_img.set_title(f"Observation t={i}")
                ax_img.axis("off")
                ax_map.clear()

                plot_trajectory(visualize_gt.cpu(), visualize_pc.cpu(), task=config['datasets']['name'], ax_map=ax_map)
                plt.tight_layout()
                plt.pause(0.1)

            ground_truth = ground_truth.mean(dim=1)  # → (B, T, D)
            estimated_state = re_particles.mean(axis=1)
            ground_truth = unnormalize_data(ground_truth, dataloader.dataset.data_config['state_stats']).to(device)
            estimated_state = unnormalize_data(estimated_state, dataloader.dataset.data_config['state_stats']).to(
                device)
            losses = _compute_losses_diffpf(estimated_state, ground_truth, i)
            if i == 98:
            # if True:
                total_test_loss_pos = total_test_loss_pos + losses['gc_action_loss_pos'].item()
                total_test_loss_ang = total_test_loss_ang + losses['gc_action_loss_ang']
                print(total_test_loss_pos)
                print(total_test_loss_ang)
                return total_test_loss_pos, total_test_loss_ang



def normalize_data(data, stats):
    min_tensor = torch.tensor(stats['min'], device=data.device, dtype=data.dtype)
    max_tensor = torch.tensor(stats['max'], device=data.device, dtype=data.dtype)
    ndata = (data - min_tensor) / (max_tensor - min_tensor)
    ndata = ndata * 2 - 1
    return ndata


def unnormalize_data(ndata, stats):
    min_tensor = torch.tensor(stats['min'], device=ndata.device, dtype=ndata.dtype)
    max_tensor = torch.tensor(stats['max'], device=ndata.device, dtype=ndata.dtype)

    data = (ndata + 1) / 2  # [-1, 1] → [0, 1]
    data = data * (max_tensor - min_tensor) + min_tensor  # [0, 1] → [min, max]

    return data

def model_output(
        model: nn.Module,
        noise_scheduler: DDPMScheduler,
        obs_cond,
        pred_horizon: int,
        action_dim: int,
        device: torch.device,
):
    noisy_diffusion_output = torch.randn((len(obs_cond), pred_horizon, action_dim), device=device)
    diffusion_output = noisy_diffusion_output

    for k in noise_scheduler.timesteps[:]:
        noise_pred = model(
            "noise_pred_net",
            sample=diffusion_output,
            timestep=k.unsqueeze(-1).repeat(diffusion_output.shape[0]).to(device),
            global_cond=obs_cond
        )

        diffusion_output = noise_scheduler.step(
            model_output=noise_pred,
            timestep=k,
            sample=diffusion_output
        ).prev_sample

    gc_actions = diffusion_output

    return gc_actions

def eval_loop_diffpf(
        model: nn.Module,
        visualize,
        noise_scheduler: DDPMScheduler,
        test_dataloaders,
        epoch: int,
        device: torch.device,
):
    ema_model = EMAModel(model=model, power=0.75)
    loader = test_dataloaders
    a = time.time()
    rmse_xy, rmse_theta = evaluate_diffpf(
        eval_type='maze',
        visualize=visualize,
        ema_model=ema_model,
        dataloader=loader,
        device=device,
        noise_scheduler=noise_scheduler,
        epoch=epoch,
    )
    b = time.time()
    # print('time', b - a)
    return rmse_xy, rmse_theta


def load_model(model, checkpoint: dict) -> None:
    state_dict = checkpoint
    model.load_state_dict(state_dict, strict=False)

def main(config):
    if torch.cuda.is_available():
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([str(x) for x in config["gpu_ids"]])
    first_gpu_id = config["gpu_ids"][0]
    device = torch.device(f"cuda:{first_gpu_id}" if torch.cuda.is_available() else "cpu")

    cudnn.benchmark = True

    test_dataset =DiffPF_Dataset(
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
            return torch.cat((vector_high, vector_low), dim=1)

    state_extractor = state_extractor()

    model = DiffPF(
        vision_encoder=vision_encoder,
        noise_pred_net=noise_pred_net,
        state_extractor=state_extractor
    )

    total_params = sum(p.numel() for p in vision_encoder.parameters() if p.requires_grad)
    print(total_params)

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config["num_diffusion_iters"],
        beta_schedule='squaredcos_cap_v2',
        clip_sample=True,
        prediction_type='epsilon'
    )

    current_epoch = 0
    if "load_run" in config:
        load_project_folder = os.path.join("logs", config["load_run"])
        print("Loading model from ", load_project_folder)
        latest_path = os.path.join(load_project_folder, "latest.pth")
        latest_checkpoint = torch.load(latest_path)  # f"cuda:{}" if torch.cuda.is_available() else "cpu")
        load_model(model, latest_checkpoint)

    rmse_xy, rmse_theta = eval_loop_diffpf(
        model=model,
        visualize=config["visualize"],
        noise_scheduler=noise_scheduler,
        test_dataloaders=test_loader,
        epoch=current_epoch,
        device=device
    )
    return rmse_xy, rmse_theta

import numpy as np
import yaml
with open("config/nav01_step1.yaml", "r") as f:
    config = yaml.safe_load(f)

config['load_run'] = 'nav01/new_step2'
config['visualize'] = True
config['particle_num_eva'] = config['particle_number']

pos_errors = []
ang_errors = []

for i in range(1):
    print(f"=====> Evaluation {i+1}/50")
    rmse_xy, rmse_theta = main(config)
    pos_errors.append(rmse_xy)
    ang_errors.append(rmse_theta)

pos_errors = np.array(pos_errors)
ang_errors = np.array(ang_errors)

print(f"\nPosition RMSE: {pos_errors.mean():.2f} ± {pos_errors.std(ddof=1):.2f}")
print(f"Angle RMSE: {ang_errors.mean():.3f} ± {ang_errors.std(ddof=1):.3f}")
