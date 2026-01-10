import os
import numpy as np
from PIL import Image
import pickle
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
matplotlib.use('TkAgg')

def wrap_angle(angle):
    """Wrap angles to [-pi, pi]."""
    return ((angle - np.pi) % (2 * np.pi)) - np.pi

def load_and_process_data(file_path, num_trajectories=1000, steps_per_trajectory=100):
    """Load and preprocess data from .npz file."""
    raw_data = dict(np.load(file_path))

    # Reshape data to (num_trajectories, steps, ...)
    for key in raw_data:
        raw_data[key] = raw_data[key][:num_trajectories * steps_per_trajectory]
        raw_data[key] = np.reshape(
            raw_data[key],
            [num_trajectories, steps_per_trajectory] + list(raw_data[key].shape[1:])
        ).astype('float32')

    # Convert angles from degrees to radians and wrap to [-pi, pi]
    for key in ['pose', 'vel']:
        raw_data[key][:, :, 2] *= np.pi / 180
    raw_data['pose'][:, :, 2] = wrap_angle(raw_data['pose'][:, :, 2])

    # Return only RGB observations and poses
    processed = {
        'o': raw_data['rgbd'][..., :3],  # shape: (1000, 100, 32, 32, 3)
        's': raw_data['pose']            # shape: (1000, 100, 3)
    }

    return processed

def save_observations(observations, output_dir):
    """Save each RGB image frame into its corresponding trajectory folder."""
    for traj_idx in range(observations.shape[0]):
        traj_folder = os.path.join(output_dir, str(traj_idx))
        os.makedirs(traj_folder, exist_ok=True)

        for frame_idx in range(observations.shape[1]):
            frame = observations[traj_idx, frame_idx]
            img = Image.fromarray(frame.astype(np.uint8))
            img.save(os.path.join(traj_folder, f'{frame_idx}.png'))

def save_poses(poses, output_dir):
    """Save each trajectory's poses as both .txt and .pkl files."""
    for traj_idx in range(poses.shape[0]):
        traj_folder = os.path.join(output_dir, str(traj_idx))
        os.makedirs(traj_folder, exist_ok=True)

        traj_poses = poses[traj_idx]  # shape: (100, 3)

        # Save as .txt (one line per pose)
        txt_path = os.path.join(traj_folder, 'poses.txt')
        np.savetxt(txt_path, traj_poses, fmt='%.6f')

        # Save as .pkl (pickled array)
        pkl_path = os.path.join(traj_folder, 'poses.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump(traj_poses, f)

def process():
    input_file = ('/home/xxxx/diffusion_model/ex3-global_localization/'
                  'data/nav01_train.npz')
    output_dir = 'processed_data/nav01_train'
    os.makedirs(output_dir, exist_ok=True)

    # Load and process data
    processed_data = load_and_process_data(input_file)
    processed_data = processed_data['s']
    min_vals = np.min(processed_data, axis=(0, 1))  # shape: (3,)
    max_vals = np.max(processed_data, axis=(0, 1))  # shape: (3,)
    mean_vals = np.mean(processed_data, axis=(0, 1))  # shape: (3,)
    std_vals = np.std(processed_data, axis=(0, 1))  # shape: (3,)

    # Save RGB images and poses
    save_observations(processed_data['o'], output_dir)
    save_poses(processed_data['s'], output_dir)

def plot_maze(maze='nav01', margin=1, means=None, stds=None, figure_name=None, show=False, pause=False, ax=None, linewidth=1.0):
    if ax is None:
        ax = plt.gca()
    if figure_name is not None:
        plt.figure(figure_name)

    if 'nav01' in maze:
        walls = np.array([
            # horizontal
            [[0, 500], [1000, 500]],
            [[400, 400], [500, 400]],
            [[600, 400], [700, 400]],
            [[800, 400], [1000, 400]],
            [[200, 300], [400, 300]],
            [[100, 200], [200, 200]],
            [[400, 200], [700, 200]],
            [[200, 100], [300, 100]],
            [[600, 100], [900, 100]],
            [[0, 0], [1000, 0]],
            # vertical
            [[0, 0], [0, 500]],
            [[100, 100], [100, 200]],
            [[100, 300], [100, 500]],
            [[200, 200], [200, 400]],
            [[200, 0], [200, 100]],
            [[300, 100], [300, 200]],
            [[300, 400], [300, 500]],
            [[400, 100], [400, 400]],
            [[500, 0], [500, 200]],
            [[600, 100], [600, 200]],
            [[700, 200], [700, 300]],
            [[800, 200], [800, 400]],
            [[900, 100], [900, 300]],
            [[1000, 0], [1000, 500]],
        ])
        rooms = [
            # [[400, 200], 300, 200]
            ]
        ax.set_xlim([-margin, 1000+margin])
        ax.set_ylim([-margin, 500+margin])

    if 'nav02' in maze:
        walls = np.array([
            # horizontal
            [[0, 900], [1500, 900]],
            [[100, 800], [400, 800]],
            [[500, 800], [600, 800]],
            [[800, 800], [1000, 800]],
            [[1100, 800], [1200, 800]],
            [[1300, 800], [1400, 800]],
            [[100, 700], [600, 700]],
            [[700, 700], [800, 700]],
            [[1000, 700], [1100, 700]],
            [[1200, 700], [1400, 700]],
            [[900, 600], [1200, 600]],
            [[1300, 600], [1500, 600]],
            [[0, 500], [100, 500]],
            [[1300, 500], [1400, 500]],
            [[100, 400], [200, 400]],
            [[1200, 400], [1400, 400]],
            [[300, 300], [800, 300]],
            [[900, 300], [1200, 300]],
            [[400, 200], [600, 200]],
            [[700, 200], [800, 200]],
            [[1200, 200], [1500, 200]],
            [[200, 100], [300, 100]],
            [[500, 100], [700, 100]],
            [[800, 100], [900, 100]],
            [[1100, 100], [1400, 100]],
            [[0, 0], [1500, 0]],
            # vertical
            [[0, 0], [0, 900]],
            [[100, 0], [100, 300]],
            [[100, 500], [100, 600]],
            [[100, 700], [100, 800]],
            [[200, 100], [200, 200]],
            [[200, 300], [200, 400]],
            [[200, 500], [200, 700]],
            [[300, 100], [300, 300]],
            [[400, 0], [400, 200]],
            [[500, 800], [500, 900]],
            [[700, 100], [700, 200]],
            [[700, 700], [700, 800]],
            [[800, 200], [800, 800]],
            [[900, 100], [900, 700]],
            [[1000, 0], [1000, 200]],
            [[1000, 700], [1000, 800]],
            [[1100, 700], [1100, 800]],
            [[1100, 100], [1100, 300]],
            [[1200, 800], [1200, 900]],
            [[1200, 400], [1200, 700]],
            [[1300, 200], [1300, 300]],
            [[1300, 500], [1300, 600]],
            [[1400, 300], [1400, 500]],
            [[1400, 700], [1400, 800]],
            [[1500, 0], [1500, 900]],
        ])
        rooms = [
            # [[900, 300], 300, 300]
            ]
        ax.set_xlim([-margin, 1500+margin])
        ax.set_ylim([-margin, 900+margin])

    if 'nav03' in maze:
        walls = np.array([
            # horizontal
            [[0, 1300], [2000, 1300]],
            [[100, 1200], [500, 1200]],
            [[600, 1200], [1400, 1200]],
            [[1600, 1200], [1700, 1200]],
            [[0, 1100], [600, 1100]],
            [[1500, 1100], [1600, 1100]],
            [[1600, 1000], [1800, 1000]],
            [[800, 1000], [900, 1000]],
            [[100, 1000], [200, 1000]],
            [[700, 900], [800, 900]],
            [[1600, 900], [1800, 900]],
            [[200, 800], [300, 800]],
            [[800, 800], [1200, 800]],
            [[1300, 800], [1500, 800]],
            [[1600, 800], [1900, 800]],
            [[900, 700], [1400, 700]],
            [[1500, 700], [1600, 700]],
            [[1700, 700], [1900, 700]],
            [[700, 600], [800, 600]],
            [[1400, 600], [1500, 600]],
            [[1600, 600], [1700, 600]],
            [[100, 500], [200, 500]],
            [[300, 500], [500, 500]],
            [[600, 500], [700, 500]],
            [[1400, 500], [1900, 500]],
            [[100, 400], [200, 400]],
            [[400, 400], [600, 400]],
            [[1500, 400], [1600, 400]],
            [[1700, 400], [1800, 400]],
            [[200, 300], [300, 300]],
            [[400, 300], [500, 300]],
            [[600, 300], [800, 300]],
            [[900, 300], [1100, 300]],
            [[1300, 300], [1500, 300]],
            [[1600, 300], [1700, 300]],
            [[100, 200], [200, 200]],
            [[500, 200], [600, 200]],
            [[800, 200], [1100, 200]],
            [[1200, 200], [1400, 200]],
            [[1500, 200], [1600, 200]],
            [[200, 100], [300, 100]],
            [[500, 100], [800, 100]],
            [[1000, 100], [1200, 100]],
            [[1400, 100], [1600, 100]],
            [[1800, 100], [1900, 100]],
            [[0, 0], [2000, 0]],
            # vertical
            [[0, 0], [0, 1300]],
            [[100, 0], [100, 300]],
            [[100, 400], [100, 1000]],
            [[200, 300], [200, 400]],
            [[200, 600], [200, 800]],
            [[200, 900], [200, 1000]],
            [[300, 100], [300, 600]],
            [[300, 800], [300, 1100]],
            [[400, 0], [400, 300]],
            [[400, 1200], [400, 1300]],
            [[500, 100], [500, 200]],
            [[600, 200], [600, 400]],
            [[600, 1100], [600, 1200]],
            [[700, 200], [700, 300]],
            [[700, 400], [700, 1100]],
            [[800, 100], [800, 200]],
            [[800, 300], [800, 500]],
            [[800, 600], [800, 700]],
            [[800, 1000], [800, 1100]],
            [[900, 0], [900, 100]],
            [[900, 300], [900, 600]],
            [[900, 900], [900, 1200]],
            [[1000, 100], [1000, 200]],
            [[1200, 100], [1200, 200]],
            [[1300, 0], [1300, 100]],
            [[1400, 100], [1400, 700]],
            [[1500, 700], [1500, 1000]],
            [[1500, 1100], [1500, 1200]],
            [[1600, 200], [1600, 400]],
            [[1600, 600], [1600, 700]],
            [[1600, 1000], [1600, 1100]],
            [[1600, 1200], [1600, 1300]],
            [[1700, 1100], [1700, 1200]],
            [[1700, 700], [1700, 800]],
            [[1700, 500], [1700, 600]],
            [[1700, 0], [1700, 300]],
            [[1800, 100], [1800, 400]],
            [[1800, 600], [1800, 700]],
            [[1800, 900], [1800, 1200]],
            [[1900, 800], [1900, 1300]],
            [[1900, 100], [1900, 600]],
            [[2000, 0], [2000, 1300]],
        ])
        rooms = [
                # [[300, 500], 400, 600],
                #  [[900, 800], 600, 400],
                #  [[900, 300], 500, 400],
                 ]
        ax.set_xlim([-margin, 2000 + margin])
        ax.set_ylim([-margin, 1300 + margin])

    if means is not None:
        walls -= means['pose'][:, :, :2]
    if stds is not None:
        walls /= stds['pose'][:, :, :2]
    # color = (0.8, 0.8, 0.8)
    color = (0, 0, 0)

    ax.plot(walls[:, :, 0].T, walls[:, :, 1].T, color=color, linewidth=linewidth)
    for room in rooms:
        ax.add_patch(Rectangle(*room, facecolor=(0.85, 0.85, 0.85), linewidth=0))
    ax.set_aspect('equal')

def plot_trajectory(data, task, image_dir=None, step_pause=1, linewidth=0.5, arrow_scale=20):
    """
    Plot trajectory with dynamic orientation and optional image display.
    """
    fig, (ax_map, ax_img) = plt.subplots(1, 2, figsize=(12, 6))
    ax_map.set_aspect('equal')
    ax_map.set_title("Trajectory")
    ax_img.set_title("Current Image")
    ax_img.axis('off')
    plot_maze(task, ax=ax_map)
    # Load first image if available
    if image_dir:
        img0_path = os.path.join(image_dir, '0.png')
        img0 = np.array(Image.open(img0_path))
        img_disp = ax_img.imshow(img0)
    else:
        img_disp = None

    # Draw initial pose
    x0, y0, theta0 = data[0, 0], data[0, 1], data[0, 2]
    dx0 = np.cos(theta0) * arrow_scale
    dy0 = np.sin(theta0) * arrow_scale
    ax_map.plot(x0, y0, 'bo', markersize=4)
    arrow = ax_map.quiver(x0, y0, dx0, dy0, angles='xy', scale_units='xy', scale=0.5, color='blue', width=0.005)
    plt.pause(step_pause)

    for i in range(1, len(data)):
        x_prev, y_prev = data[i - 1, 0], data[i - 1, 1]
        x, y, theta = data[i, 0], data[i, 1], data[i, 2]

        # Plot path
        ax_map.plot([x_prev, x], [y_prev, y], '-', color='red', linewidth=linewidth)
        ax_map.plot(x, y, 'bo', markersize=5)

        # Remove previous arrow
        arrow.remove()

        # New arrow
        dx = np.cos(theta) * arrow_scale
        dy = np.sin(theta) * arrow_scale
        arrow = ax_map.quiver(x, y, dx, dy, angles='xy', scale_units='xy', scale=0.5, color='blue', width=0.005)

        # Update image
        if image_dir:
            img_path = os.path.join(image_dir, f'{i}.png')
            if os.path.exists(img_path):
                img = np.array(Image.open(img_path))
                img_disp.set_data(img)
                ax_img.set_title(f"Frame {i}")

        plt.pause(step_pause)

def check():
    task = 'nav03'
    traj_id = 100
    base_path = f'processed_data/{task}_train/{traj_id}'

    if task == 'nav01':
        plt.figure(figsize=[10, 5])
    elif task == 'nav02':
        plt.figure(figsize=[15, 9])
    elif task == 'nav03':
        plt.figure(figsize=[20, 13])

    with open(os.path.join(base_path, 'poses.pkl'), 'rb') as f:
        data = pickle.load(f)

    plot_trajectory(data, image_dir=base_path, linewidth=0.5, step_pause=2, task=task)

    plt.tick_params(top=False, bottom=False, left=False, right=False, labelleft=False, labelbottom=False)
    plt.tight_layout()
    plt.show()

def compute_staticstics(data):

    means = dict()
    stds = dict()
    state_step_sizes = []
    state_mins = []
    state_maxs = []

    for key in 'osa':
        # compute means
        means[key] = np.mean(data[key], axis=(0, 1), keepdims=True)
        if key == 's':
            means[key][:, :, 2] = 0  # don't touch orientation because we'll feed this into cos/sin functions
        if key == 'a':
            means[key][:, :, :] = 0  # don't change means of velocities, 0.0, positive and negative values have semantics

        # compute stds
        axis = tuple(range(len(data[key].shape) - 1))  # compute std by averaging over all but the last dimension
        stds[key] = np.std(data[key] - means[key], axis=axis, keepdims=True)
        if key == 's':
            stds[key][:, :, :2] = np.mean(stds[key][:, :, :2])  # scale x and by by the same amount
        if key == 'a':
            stds[key][:, :, :2] = np.mean(stds[key][:, :, :2])  # scale x and by by the same amount

    # compute average step size in x, y, and theta for the distance metric
    for i in range(3):
        steps = np.reshape(data['s'][:, 1:, i] - data['s'][:, :-1, i], [-1])
        if i == 2:
            steps = wrap_angle(steps)
        state_step_sizes.append(np.mean(abs(steps)))
    state_step_sizes[0] = state_step_sizes[1] = (state_step_sizes[0] + state_step_sizes[1]) / 2
    state_step_sizes = np.array(state_step_sizes)

    # compute min and max in x, y and theta
    for i in range(3):
        state_mins.append(np.min(data['s'][:, :, i]))
        state_maxs.append(np.max(data['s'][:, :, i]))
    state_mins = np.array(state_mins)
    state_maxs = np.array(state_maxs)

    return means, stds, state_step_sizes, state_mins, state_maxs

def noisyfy_all_images(root_dir,crop_size=24,noise_std=20,save_to_same_place=True, save_root=None):
    for folder_id in range(1000):
        folder_path = os.path.join(root_dir, str(folder_id))
        if not os.path.isdir(folder_path):
            continue
        for img_id in range(100):
            img_path = os.path.join(folder_path, f"{img_id}.png")
            if not os.path.exists(img_path):
                continue
            img = Image.open(img_path).convert("RGB")
            img_np = np.array(img).astype(np.float32)
            h, w, c = img_np.shape

            if h < crop_size or w < crop_size:
                continue
            offset_y = np.random.randint(0, h - crop_size + 1)
            offset_x = np.random.randint(0, w - crop_size + 1)
            cropped = img_np[offset_y:offset_y + crop_size, offset_x:offset_x + crop_size, :]

            noise = np.random.normal(0.0, noise_std, cropped.shape)
            noisy = np.clip(cropped + noise, 0, 255).astype(np.uint8)

            out_img = Image.fromarray(noisy)

            if save_to_same_place:
                out_img.save(img_path)
            else:
                out_folder = os.path.join(save_root, str(folder_id))
                os.makedirs(out_folder, exist_ok=True)
                out_img.save(os.path.join(out_folder, f"{img_id}.png"))

        print(f"Processed folder {folder_id}")

if __name__ == "__main__":
    # check()
    # process()
    # compute_staticstics()
    noisyfy_all_images(root_dir="/home/xxxx/diffusion_model/ex3-global_localization/train/processed_data/nav01_train")
