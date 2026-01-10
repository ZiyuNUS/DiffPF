# import wandb
# import numpy as np
# import tqdm
# import itertools
#
# from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
# from diffusers.training_utils import EMAModel
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import DataLoader
# from torch.optim import Adam
#
# def _compute_losses_dnd(
#         ema_model,
#         dataloader,
#         noise_scheduler,
#         batch_obs_images,
#         particles,
#         ground_truth,
#         device: torch.device,
# ):
#     pred_horizon = 4
#     action_dim = 3
#
#     model_output_dict = model_output(
#         ema_model,
#         noise_scheduler,
#         batch_obs_images,
#         particles,
#         pred_horizon,
#         action_dim,
#         device=device,
#     )
#     gc_actions = model_output_dict['gc_actions']
#     gc_actions = unnormalize_data(gc_actions.cpu(),
#                                   dataloader.dataset.data_config['state_stats']).to(device)
#     gc_actions = gc_actions[:, 1, :].cpu().detach().numpy()
#     ground_truth = ground_truth[:, 1, :3].cpu().detach().numpy()
#
#     rmse_xy = np.sqrt(np.mean((ground_truth[:, :2] - gc_actions[:, :2]) ** 2))
#     rmse_theta = np.sqrt(np.mean((ground_truth[:, 2] - gc_actions[:, 2]) ** 2))
#
#     results = {"gc_action_loss_pos": rmse_xy,
#                "gc_action_loss_ang": rmse_theta, }
#     return results
#
#
# def train_dnd(
#         config,
#         model: nn.Module,
#         ema_model: EMAModel,
#         optimizer: Adam,
#         dataloader: DataLoader,
#         device: torch.device,
#         noise_scheduler: DDPMScheduler,
#         print_log_freq: int = 100,
#         wandb_log_freq: int = 10,
#         use_wandb: bool = True,
# ):
#     model.train()
#     total_train_loss_pos = 0
#     total_train_loss_ang = 0
#
#     with tqdm.tqdm(dataloader, desc="Train Batch", leave=False) as tepoch:
#         for i, data in enumerate(tepoch):
#             (
#                 obs_image,
#                 ground_truth,
#             ) = data
#
#             all_ground_truth = ground_truth
#             ground_truth = ground_truth[:, :, :3]
#             B = obs_image.shape[0]
#
#             obs_images = torch.split(obs_image, 3, dim=1)
#             batch_obs_images = torch.cat(obs_images, dim=1).to(device)
#             particles = torch.zeros(B, config['prediction_size'] * config['particle_number']).to(device)
#
#             obsgoal_cond = model("vision_encoder", obs_img=batch_obs_images)
#             obsgoal_cond = model("state_extractor", obs_img=obsgoal_cond,state_vector=particles)
#             ground_truth = normalize_data(ground_truth,
#                                           dataloader.dataset.data_config['state_stats']).to(device)
#             noise = torch.randn(ground_truth.shape, device=device)
#             timesteps = torch.randint(
#                 0, noise_scheduler.config.num_train_timesteps,
#                 (B,), device=device
#             ).long()
#             noisy_action = noise_scheduler.add_noise(ground_truth, noise, timesteps).to(torch.float32)
#
#             noise_pred = model("noise_pred_net", sample=noisy_action, timestep=timesteps, global_cond=obsgoal_cond)
#
#             def action_reduce(unreduced_loss: torch.Tensor):
#                 while unreduced_loss.dim() > 1:
#                     unreduced_loss = unreduced_loss.mean(dim=-1)
#                 return unreduced_loss.mean()
#
#             loss = action_reduce(F.mse_loss(noise_pred, noise, reduction="none"))
#             optimizer.zero_grad()
#             loss.backward()
#             optimizer.step()
#
#             ema_model.step(model)
#
#             loss_cpu = loss.item()
#             tepoch.set_postfix(loss=loss_cpu)
#             if use_wandb:
#                 wandb.log({"diffusion_loss": loss.item()})
#             if i % print_log_freq == 0:
#                 losses = _compute_losses_dnd(
#                     ema_model.averaged_model,
#                     dataloader,
#                     noise_scheduler,
#                     batch_obs_images,
#                     particles,
#                     all_ground_truth,
#                     device,
#                 )
#                 total_train_loss_pos = total_train_loss_pos + losses['gc_action_loss_pos'].item()
#                 total_train_loss_ang = total_train_loss_ang + losses['gc_action_loss_ang'].item()
#         if use_wandb and wandb_log_freq != 0:
#             log_data = {
#                 'pos_loss (train)': total_train_loss_pos / (i + 1),
#                 'ang_loss (train)': total_train_loss_ang / (i + 1)
#             }
#             wandb.log(log_data, commit=True)
#
#
# def evaluate_dnd(
#         config,
#         eval_type: str,
#         ema_model: EMAModel,
#         dataloader: DataLoader,
#         device: torch.device,
#         noise_scheduler: DDPMScheduler,
#         epoch: int,
#         print_log_freq: int = 100,
#         wandb_log_freq: int = 10,
#         use_wandb: bool = True,
# ):
#     ema_model = ema_model.averaged_model
#     ema_model.eval()
#
#     num_batches = len(dataloader)
#     total_test_loss_pos = 0
#     total_test_loss_ang = 0
#
#     with tqdm.tqdm(
#             itertools.islice(dataloader, num_batches),
#             total=num_batches,
#             dynamic_ncols=True,
#             desc=f"Evaluating {eval_type} for epoch {epoch}",
#             leave=False) as tepoch:
#         for i, data in enumerate(tepoch):
#             (
#                 obs_image,
#                 ground_truth,
#             ) = data
#
#             all_ground_truth = ground_truth
#             ground_truth = ground_truth[:, :, :3]
#             B = obs_image.shape[0]
#
#             obs_images = torch.split(obs_image, 3, dim=1)
#             batch_obs_images = torch.cat(obs_images, dim=1).to(device)
#             particles = torch.zeros(B, config['prediction_size'] * config['particle_number']).to(device)
#
#             obsgoal_cond = ema_model("vision_encoder", obs_img=batch_obs_images)
#             obsgoal_cond = ema_model("state_extractor", obs_img=obsgoal_cond, state_vector=particles)
#             ground_truth = normalize_data(ground_truth[:, :, :3],
#                                           dataloader.dataset.data_config['state_stats']).to(device)
#             noise = torch.randn(ground_truth.shape, device=device)
#             timesteps = torch.randint(
#                 0, noise_scheduler.config.num_train_timesteps,
#                 (B,), device=device
#             ).long()
#             noisy_actions = noise_scheduler.add_noise(ground_truth, noise, timesteps).to(torch.float32)
#
#             goal_mask_noise_pred = ema_model("noise_pred_net", sample=noisy_actions, timestep=timesteps,
#                                              global_cond=obsgoal_cond)
#             goal_mask_loss = nn.functional.mse_loss(goal_mask_noise_pred, noise)
#
#             loss_cpu = goal_mask_loss.item()
#             tepoch.set_postfix(loss=loss_cpu)
#             if use_wandb:
#                 wandb.log({"diffusion_eval_loss (test)": goal_mask_loss})
#             if i % print_log_freq == 0 and print_log_freq != 0:
#                 losses = _compute_losses_dnd(
#                     ema_model,
#                     dataloader,
#                     noise_scheduler,
#                     batch_obs_images,
#                     particles,
#                     all_ground_truth,
#                     device,
#                 )
#                 total_test_loss_pos = total_test_loss_pos + losses['gc_action_loss_pos'].item()
#                 total_test_loss_ang = total_test_loss_ang + losses['gc_action_loss_ang'].item()
#         if use_wandb and wandb_log_freq != 0:
#             log_data = {
#                 'pos_loss (test)': total_test_loss_pos / (i + 1),
#                 'ang_loss (test)': total_test_loss_ang / (i + 1)
#             }
#             wandb.log(log_data, commit=True)
#
#
# def normalize_data(data, stats):
#     min_tensor = torch.tensor(stats['min'], device=data.device, dtype=data.dtype)
#     max_tensor = torch.tensor(stats['max'], device=data.device, dtype=data.dtype)
#     ndata = (data - min_tensor) / (max_tensor - min_tensor)
#     ndata = ndata * 2 - 1
#     return ndata
#
#
# def unnormalize_data(ndata, stats):
#     min_tensor = torch.tensor(stats['min'], device=ndata.device, dtype=ndata.dtype)
#     max_tensor = torch.tensor(stats['max'], device=ndata.device, dtype=ndata.dtype)
#
#     data = (ndata + 1) / 2  # [-1, 1] → [0, 1]
#     data = data * (max_tensor - min_tensor) + min_tensor  # [0, 1] → [min, max]
#
#     return data
#
# def model_output(
#         model: nn.Module,
#         noise_scheduler: DDPMScheduler,
#         batch_obs_images: torch.Tensor,
#         particles,
#         pred_horizon: int,
#         action_dim: int,
#         device: torch.device,
# ):
#     obs_cond = model("vision_encoder", obs_img=batch_obs_images)
#     obs_cond = model("state_extractor", obs_img=obs_cond, state_vector=particles)
#     noisy_diffusion_output = torch.randn((len(obs_cond), pred_horizon, action_dim), device=device)
#     diffusion_output = noisy_diffusion_output
#
#     for k in noise_scheduler.timesteps[:]:
#         noise_pred = model(
#             "noise_pred_net",
#             sample=diffusion_output,
#             timestep=k.unsqueeze(-1).repeat(diffusion_output.shape[0]).to(device),
#             global_cond=obs_cond
#         )
#
#         diffusion_output = noise_scheduler.step(
#             model_output=noise_pred,
#             timestep=k,
#             sample=diffusion_output
#         ).prev_sample
#
#     gc_actions = diffusion_output
#
#     return {'gc_actions': gc_actions,}

import wandb
import numpy as np
import tqdm
import itertools
import matplotlib.pyplot as plt
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam

def _compute_losses_diffpf(estimated_state,ground_truth,device: torch.device,):
    estimated_state = estimated_state[:, 1, :].cpu().detach().numpy()
    ground_truth = ground_truth[:, 1, :3].cpu().detach().numpy()
    rmse_xy = np.sqrt(np.mean((ground_truth[:, :2] - estimated_state[:, :2]) ** 2))
    rmse_theta = np.sqrt(np.mean((ground_truth[:, 2] - estimated_state[:, 2]) ** 2))

    results = {"gc_action_loss_pos": rmse_xy,
               "gc_action_loss_ang": rmse_theta, }
    return results

def wrap_angle(angle):
    return ((angle - np.pi) % (2 * np.pi)) - np.pi

def normalize_data(data, stats):
    min_tensor = torch.tensor(stats['min'], device=data.device, dtype=data.dtype)
    max_tensor = torch.tensor(stats['max'], device=data.device, dtype=data.dtype)
    ndata = (data - min_tensor) / (max_tensor - min_tensor)
    ndata = ndata * 2 - 1
    return ndata

def normalize_noise(data, stats):
    min_tensor = torch.tensor(stats['min'], device=data.device, dtype=data.dtype)
    max_tensor = torch.tensor(stats['max'], device=data.device, dtype=data.dtype)
    ndata = data / (max_tensor - min_tensor)
    ndata = ndata * 2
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
        # stds = torch.tensor([10.0, 10.0, 0.1], device=dx.device)
        stds = torch.tensor([15.0, 15.0, 0.1], device=dx.device)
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

def train_diffpf(
        config,
        model: nn.Module,
        ema_model: EMAModel,
        optimizer: Adam,
        dataloader: DataLoader,
        device: torch.device,
        noise_scheduler: DDPMScheduler,
        print_log_freq: int = 100,
        wandb_log_freq: int = 10,
        use_wandb: bool = True,
):
    model.train()
    total_train_loss_pos = 0
    total_train_loss_ang = 0

    with tqdm.tqdm(dataloader, desc="Train Batch", leave=False) as tepoch:
        for i, data in enumerate(tepoch):
            (
                obs_image,
                ground_truth,
            ) = data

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
            image_features = model("vision_encoder", obs_img=batch_obs_images)

            if i % 99 == 0:
                particles = torch.zeros(B, config['prediction_size'] * config['particle_number']).to(device)
                particles = particles.repeat_interleave(config['particle_number'], dim=0)
                obs_cond = model("state_extractor", obs_img=image_features, state_vector=particles)
            else:
                particles = torch.load('particles.pt').to(device)
                predict_particles = predict_next_pose(dataloader, ground_truth, last_pos, particles,
                                                      use_body_frame=True, noise=True)
                predict_particles.zero_()
                obs_cond = model("state_extractor", obs_img=image_features, state_vector=predict_particles)

            re_particles = model_output(ema_model.averaged_model, noise_scheduler, obs_cond,
                                        pred_horizon=4, action_dim=3, device=device)
            torch.save(re_particles, 'particles.pt')

            noise = torch.randn(ground_truth.shape, device=device)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (B * config["particle_number"],), device=device
            ).long()
            noisy_action = noise_scheduler.add_noise(ground_truth, noise, timesteps).to(torch.float32)

            noise_pred = model("noise_pred_net", sample=noisy_action, timestep=timesteps, global_cond=obs_cond)

            def action_reduce(unreduced_loss: torch.Tensor):
                while unreduced_loss.dim() > 1:
                    unreduced_loss = unreduced_loss.mean(dim=-1)
                return unreduced_loss.mean()

            loss = action_reduce(F.mse_loss(noise_pred, noise, reduction="none"))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ema_model.step(model)

            loss_cpu = loss.item()
            tepoch.set_postfix(loss=loss_cpu)
            if use_wandb:
                wandb.log({"diffusion_loss": loss.item()})
            if i % print_log_freq == 0:
                ground_truth = ground_truth.reshape(B, config['particle_number'], 4, 3)
                re_particles = re_particles.reshape(B, config['particle_number'], 4, 3)
                ground_truth = ground_truth.mean(dim=1)  # → (B, T, D)
                estimated_state = re_particles.mean(axis=1)
                ground_truth = unnormalize_data(ground_truth, dataloader.dataset.data_config['state_stats']).to(device)
                estimated_state = unnormalize_data(estimated_state, dataloader.dataset.data_config['state_stats']).to(device)
                losses = _compute_losses_diffpf(estimated_state,ground_truth,device)
                total_train_loss_pos = total_train_loss_pos + losses['gc_action_loss_pos'].item()
                total_train_loss_ang = total_train_loss_ang + losses['gc_action_loss_ang'].item()
        if use_wandb and wandb_log_freq != 0:
            log_data = {
                'pos_loss (train)': total_train_loss_pos / (i + 1),
                'ang_loss (train)': total_train_loss_ang / (i + 1)
            }
            wandb.log(log_data, commit=True)


def evaluate_diffpf(
        config,
        eval_type: str,
        ema_model: EMAModel,
        dataloader: DataLoader,
        device: torch.device,
        noise_scheduler: DDPMScheduler,
        epoch: int,
        print_log_freq: int = 100,
        wandb_log_freq: int = 10,
        use_wandb: bool = True,
):
    ema_model = ema_model.averaged_model
    ema_model.eval()

    num_batches = len(dataloader)
    total_test_loss_pos = 0
    total_test_loss_ang = 0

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
                particles = torch.load('eva_particles.pt').to(device)
                predict_particles = predict_next_pose(dataloader, ground_truth, last_pos, particles,
                                                      use_body_frame=True, noise=True)
                predict_particles.zero_()
                obs_cond = ema_model("state_extractor", obs_img=image_features, state_vector=predict_particles)

            re_particles = model_output(ema_model, noise_scheduler, obs_cond,
                                        pred_horizon=4, action_dim=3, device=device)
            torch.save(re_particles, 'eva_particles.pt')

            noise = torch.randn(ground_truth.shape, device=device)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (B * config["particle_number"],), device=device
            ).long()
            noisy_actions = noise_scheduler.add_noise(ground_truth, noise, timesteps).to(torch.float32)

            goal_mask_noise_pred = ema_model("noise_pred_net", sample=noisy_actions, timestep=timesteps,
                                             global_cond=obs_cond)
            goal_mask_loss = nn.functional.mse_loss(goal_mask_noise_pred, noise)

            if use_wandb:
                wandb.log({"diffusion_eval_loss (test)": goal_mask_loss})
            if i % print_log_freq == 0 and print_log_freq != 0:
                ground_truth = ground_truth.reshape(B, config['particle_number'], 4, 3)
                re_particles = re_particles.reshape(B, config['particle_number'], 4, 3)
                ground_truth = ground_truth.mean(dim=1)  # → (B, T, D)
                estimated_state = re_particles.mean(axis=1)
                ground_truth = unnormalize_data(ground_truth, dataloader.dataset.data_config['state_stats']).to(device)
                estimated_state = unnormalize_data(estimated_state, dataloader.dataset.data_config['state_stats']).to(device)
                losses = _compute_losses_diffpf(estimated_state, ground_truth, device)
                total_test_loss_pos = total_test_loss_pos + losses['gc_action_loss_pos'].item()
                total_test_loss_ang = total_test_loss_ang + losses['gc_action_loss_ang']
        if use_wandb and wandb_log_freq != 0:
            log_data = {
                'pos_loss (test)': total_test_loss_pos / (i + 1),
                'ang_loss (test)': total_test_loss_ang / (i + 1)
            }
            wandb.log(log_data, commit=True)