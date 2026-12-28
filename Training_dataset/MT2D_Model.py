"""
================================================================================
Magnetotelluric 2D Random Model Generator
================================================================================
Description:
    Generate 2D random conductivity models for Magnetotelluric (MT) method using
    Gaussian random fields. Includes model grid construction, Gaussian random field
    generation, boundary interpolation, and forward modeling.
Main features:
    - Supports multi-scale grid design (fine near surface, coarse at depth)
    - Generates random conductivity distribution based on Gaussian random fields
    - Automatic handling of air layer and boundary extension zones
    - Supports forward modeling for TE and TM modes
    - Parallel computing for efficiency
Applications:
    - Magnetotelluric forward modeling
    - Machine learning training data generation
    - Inversion algorithm testing
================================================================================
"""
import torch
from Gaussian_Random_Fields import *
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
from timeit import default_timer
from itertools import product
from MT2D_FDM import *
from scipy.optimize import fsolve
# ==================== Set random seeds for reproducibility ====================
# PyTorch random seed (for deep learning operations)
torch.manual_seed(430)
torch.cuda.manual_seed_all(430)
# NumPy random seed (for Gaussian random field generation)
# np.random.seed(123)
import scipy.io as scio
# ================================================================================
# Grid-based anomaly block generation function
# ================================================================================
def add_grid_block_anomaly(model0, num_blocks_range=(1, 4), resistivity_ranges=None, shape_types=('rectangle', 'ellipse'), avoid_overlap=True):
    """
    Embed random anomalies in the core grid.
    Parameters:
    model0 : ndarray Input background model (nz x ny)
    num_blocks_range : tuple Range of number of anomalies (min, max)
    resistivity_ranges : list of tuples List of resistivity ranges, format: [(log_min, log_max, probability), ...]
        Default: high resistivity (33%), medium (34%), low (33%)
    shape_types : tuple Shapes of anomalies, options: 'rectangle', 'ellipse'
    avoid_overlap : bool Whether to avoid overlapping anomalies
    Returns:
    model0 : ndarray Model with embedded anomalies
    """
    nz, ny = model0.shape
    # Default resistivity ranges: high, medium, low
    if resistivity_ranges is None:
        resistivity_ranges = [(-4.0, -3.0, 0.33),   # high resistivity block (0.0001-0.001 S/m)
                              (-2.5, -1.5, 0.34),   # medium resistivity block (0.003-0.03 S/m)
                              (-1.0, 0.5, 0.33) ]   # low resistivity block (0.1-3 S/m)
    # Randomly determine number of anomalies
    num_blocks = np.random.randint(num_blocks_range[0], num_blocks_range[1])
    # Track occupied areas (to avoid overlap)
    occupied = np.zeros((nz, ny), dtype=bool) if avoid_overlap else None
    # Store masks and values for all anomalies
    anomaly_masks = []
    anomaly_values = []
    for _ in range(num_blocks):
        max_attempts = 50
        success = False
        for attempt in range(max_attempts):
            # Randomly select shape
            shape_type = np.random.choice(shape_types)
            if shape_type == 'rectangle':
                # Rectangular anomaly
                width = np.random.randint(10, min(50, ny//2))
                height = np.random.randint(5, min(20, nz//3))
                # Ensure within bounds
                if width >= ny - 10 or height >= nz - 10:
                    continue
                y_start = np.random.randint(5, ny - width - 5)
                z_start = np.random.randint(5, nz - height - 5)
                y_end = y_start + width
                z_end = z_start + height
                mask = np.zeros((nz, ny), dtype=bool)
                mask[z_start:z_end, y_start:y_end] = True
                
            elif shape_type == 'ellipse':
                # Elliptical anomaly
                semi_major = np.random.randint(8, min(30, ny//3))
                semi_minor = np.random.randint(5, min(15, nz//4))
                center_y = np.random.randint(semi_major + 5, ny - semi_major - 5)
                center_z = np.random.randint(semi_minor + 5, nz - semi_minor - 5)
                Y, Z = np.meshgrid(range(ny), range(nz))
                mask = ((Y - center_y)**2 / semi_major**2 + (Z - center_z)**2 / semi_minor**2) <= 1.0
            else:
                continue
            # Check overlap
            if avoid_overlap and occupied is not None:
                if np.any(occupied & mask):
                    continue
            success = True
            break
        if not success:
            continue
        if avoid_overlap and occupied is not None:
            occupied |= mask
        # Randomly select resistivity value (based on probability distribution)
        probs = [r[2] for r in resistivity_ranges]
        probs = np.array(probs) / np.sum(probs)
        idx = np.random.choice(len(resistivity_ranges), p=probs)
        log_min, log_max, _ = resistivity_ranges[idx]
        val = np.random.uniform(log_min, log_max)
        anomaly_masks.append(mask)
        anomaly_values.append(val)
    
    # Apply all anomalies (avoid later ones overwriting earlier ones)
    for mask, val in zip(anomaly_masks, anomaly_values):
        model0[mask] = val
    # Adaptive smoothing based on average size of anomalies
    if len(anomaly_masks) > 0:
        avg_size = np.mean([np.sum(mask) for mask in anomaly_masks])
        sigma = max(0.5, min(2.0, np.sqrt(avg_size) * 0.05))
        model0 = gaussian_filter(model0, sigma=sigma)
    return model0
# ================================================================================
# Core function: Generate MT 2D random conductivity models (improved version)
# ================================================================================
def generate_model(z, y, alpha_l, n_sample, nza, n_freq, size_ky, size_kz, size_o, size_b, anomaly_prob=0.3, anomaly_config=None):
    """
    Generate MT 2D random conductivity models (improved version).
    New parameters:
    ----------------
    anomaly_prob : float  Probability of embedding anomalies (0-1), default 0.3 (30%)
    anomaly_config : dict
        Anomaly configuration parameters, including:
        - num_blocks_range: range of number of anomalies
        - resistivity_ranges: list of resistivity ranges
        - shape_types: shape types
        - avoid_overlap: whether to avoid overlap
    """
    # ============================================================================
    # 1. Basic parameters
    # ============================================================================
    freq = np.logspace(3, -2, n_freq)
    obs = np.linspace(-25000, 25000, size_o)
    # ============================================================================
    # 2. Z-direction grid (depth)
    # ============================================================================
    # Generate air layer grid, increasing exponentially upward
    z_air = -np.geomspace(50, 100000, nza+1)[::-1]
    # To simulate 20 km subsurface, use non-uniform grid: fine near surface, coarse at depth
    z_total, z_first = 10000, 20
    # Solve for appropriate growth factor r using geometric series sum formula
    def equation(r):
        return z_first * (r ** size_kz - 1) / (r - 1) - z_total
    r_z = fsolve(equation, 1.1)[0]
    zn0 = np.zeros(size_kz + 1)
    # Generate core region depth nodes
    for i in range(size_kz):
        zn0[i + 1] = zn0[i] + z_first * r_z ** i
    # Generate bottom padding grid
    z_bottom = np.geomspace(zn0[-1], 200000, size_b + 1)[1:]
    # Concatenate air padding, core region, and bottom padding nodes
    zn = np.concatenate([z_air, zn0, z_bottom])
    len_z = len(zn) - 1
    print('z_air', z_air.shape)
    print('zn0', zn0.shape)
    print('z_bottom', z_bottom.shape)
    print('zn', zn.shape)
    # ============================================================================
    # 3. Y-direction grid (horizontal)
    # ============================================================================
    y_total = 50000
    yn0 = np.linspace(-y_total / 2, y_total / 2, size_ky + 1)
    y_left = -np.geomspace(-yn0[0] + 2500, 100000, size_b + 1)[::-1]
    y_right = np.geomspace(yn0[-1] + 2500, 100000, size_b + 1)
    yn = np.concatenate([y_left, yn0, y_right])
    len_y = len(yn) - 1
    print('y_left', y_left.shape)
    print('yn0', yn0.shape)
    print('y_right', y_right.shape)
    print('yn', yn.shape)
    # ============================================================================
    # 4. Compute core region indices using actual array lengths
    # ============================================================================
    # Logic: conversion between nodes and cells.
    # With N nodes, there are N-1 cells.
    # idx_core_start: starting cell index of core region in Y direction
    idx_core_start = len(y_left)
    n_core_cells = len(yn0) - 1
    idx_core_end = idx_core_start + n_core_cells
    # ============================================================================
    # 5. Generate uniform grid and prepare interpolation
    # ============================================================================
    z_core_min, z_core_max = zn0[0], zn0[-1]
    y_core_min, y_core_max = yn0[0], yn0[-1]
    min_dz, min_dy = np.min(np.diff(zn0)), np.min(np.diff(yn0))
    nz_uni = min(int((z_core_max - z_core_min) / (min_dz * 0.5)) + 1, 256)
    ny_uni = min(int((y_core_max - y_core_min) / (min_dy * 0.5)) + 1, 512)
    z_uniform = np.linspace(z_core_min, z_core_max, nz_uni)
    y_uniform = np.linspace(y_core_min, y_core_max, ny_uni)
    z_uniform_centers = (z_uniform[:-1] + z_uniform[1:]) / 2
    y_uniform_centers = (y_uniform[:-1] + y_uniform[1:]) / 2
    zn0_centers = (zn0[:-1] + zn0[1:]) / 2
    yn0_centers = (yn0[:-1] + yn0[1:]) / 2
    Z_query, Y_query = np.meshgrid(zn0_centers, yn0_centers, indexing='ij')
    query_points = np.column_stack([Z_query.ravel(), Y_query.ravel()])
    # ============================================================================
    # 6. Loop over samples (improved version)
    # ============================================================================
    if anomaly_config is None:
        anomaly_config = {'num_blocks_range': (1, 4),'resistivity_ranges': None, 'shape_types': ('rectangle', 'ellipse'), 'avoid_overlap': True}
    
    # Pre-allocate 3D array: (samples, total depth cells, total horizontal cells)
    model = np.full((n_sample, len_z, len_y), -2.0, dtype=np.float32)
    for ii in range(n_sample):
        # --- Stage A: Generate multi-scale Gaussian random background field
        model_uniform = np.zeros((nz_uni-1, ny_uni-1))
        for alpha in alpha_l:
            model_temp0 = gaussian_random_field(alpha=alpha, shape=(nz_uni-1, ny_uni-1), mode='bound', set_1=-4, set_2=0)
            model_uniform += model_temp0
        # Stage B: Smoothing and energy normalization
        min0, max0 = np.min(model_temp0), np.max(model_temp0)
        model_uniform = gaussian_filter(model_uniform, sigma=4) / len(alpha_l)
        min1, max1 = np.min(model_uniform), np.max(model_uniform)
        if max1 > min1:
            model_uniform = (model_uniform - min1) * ((max0 - min0) / (max1 - min1)) + min0
        # Stage C: Resampling from uniform grid to non-uniform forward grid
        interpolator = RegularGridInterpolator((z_uniform_centers, y_uniform_centers), model_uniform, method='linear', bounds_error=False, fill_value=None)
        model0 = interpolator(query_points).reshape(size_kz, size_ky)
        model0 = gaussian_filter(model0, sigma=1.5)
        # Stage D: Embed structural anomalies (probability controlled)
        if anomaly_config is None:
            anomaly_config = {'num_blocks_range': (1, 4),'resistivity_ranges': None, 'shape_types': ('rectangle', 'ellipse'),'avoid_overlap': True}
        if np.random.rand() < anomaly_prob:
            model0 = add_grid_block_anomaly(model0, **anomaly_config)

        # Stage E: Insert core region into full model matrix
        model[ii, nza:nza + size_kz, idx_core_start:idx_core_end] = model0
        # Stage F: Smooth boundary transition
        pad = 5
        def get_weight(k, total_pad):
            return 1.0 - (k + 1) / (total_pad + 1)
        # Left boundary transition
        edge_val_left = model[ii, nza:nza + size_kz, idx_core_start]
        limit_left = min(pad, idx_core_start)
        for k in range(limit_left):
            w = get_weight(k, pad)
            idx = idx_core_start-1-k
            model[ii, nza:nza + size_kz, idx] = edge_val_left * w + (-2) * (1 - w)
        # Right boundary transition
        edge_val_right = model[ii, nza:nza + size_kz, idx_core_end - 1]
        limit_right = min(pad, len_y - idx_core_end)
        for k in range(limit_right):
            w = get_weight(k, pad)
            idx = idx_core_end + k
            model[ii, nza:nza + size_kz, idx] = edge_val_right * w + (-2) * (1 - w)
        # 3.Bottom boundary transition
        y_trans_start = max(0, idx_core_start - pad)
        y_trans_end = min(len_y, idx_core_end + pad)
        edge_val_bottom = model[ii, nza + size_kz - 1, y_trans_start:y_trans_end]
        limit_bottom = min(pad, len_z - (nza + size_kz))
        for k in range(limit_bottom):
            w = get_weight(k, pad)
            row_idx = nza + size_kz + k
            model[ii, row_idx, y_trans_start:y_trans_end] = edge_val_bottom * w + (-2) * (1 - w)
    # ============================================================================
    # 7. Physical constraints and format conversion
    # ============================================================================
    model[:, :nza, :] = -9.0
    model = 10 ** model
    model_k = model[:, nza:nza + size_kz, idx_core_start:idx_core_end]
    return zn, yn, freq, obs, model, zn0, yn0, model_k
# ================================================================================
# Main function: Generate MT random models and compute forward responses
# ================================================================================
def main(n_sample, num_cpus, model_name, anomaly_prob=0.3):
    """
    Main function: Generate MT random conductivity models and compute forward responses.
    Workflow:
        1. Set model parameters
        2. Generate random conductivity models
        3. Compute skin depth
        4. Parallel forward modeling (TE and TM modes)
        5. Save results to .mat file
        6. Visualize model

    anomaly_prob : float  每个样本嵌入异常体的概率 (0-1), 如 0.3 表示约 30% 样本含异常体
    """
    # --------------------------------------------------------------------------------
    # Model parameter settings (consistent with validation code: 128×64 grid)
    # --------------------------------------------------------------------------------
    np_dtype = np.float64
    z = 10e3
    y = 25e3
    nza = 10
    size_b = 10
    size_ky = 64
    size_kz = 32
    n_freq = 31
    n_obs = 25
    alpha_l = [3.0, 4.0, 5.0, 6.0, 7.0]
    print(f"异常体嵌入概率: {anomaly_prob:.0%} (每个样本独立伯努利判定)")
    # --------------------------------------------------------------------------------
    # Generate random conductivity models
    # --------------------------------------------------------------------------------
    k = int(n_sample / num_cpus)
    n_sample = int(k * num_cpus)
    zn, yn, freq, obs, sig, zn0, yn0, sig_k = generate_model(z, y, alpha_l, n_sample, nza, n_freq, size_ky, size_kz, n_obs, size_b, anomaly_prob=anomaly_prob)
    # --------------------------------------------------------------------------------
    # Initialize parallel computing environment
    # --------------------------------------------------------------------------------
    time0 = default_timer()
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=num_cpus)
    # --------------------------------------------------------------------------------
    # Skin depth check: verify model depth satisfies electromagnetic physics
    # --------------------------------------------------------------------------------
    alpha0 = 1
    skin_depth_high = 503 * alpha0 * np.sqrt(1.0 / np.mean(sig_k) / freq[0])
    skin_depth_low = 503 * alpha0 * np.sqrt(1.0 / np.mean(sig_k) / freq[-1])
    print(f"High frequency ({freq[0]:.3f} Hz) skin depth: {skin_depth_high/1000:.2f} km")
    print(f"Low frequency ({freq[-1]:.3f} Hz) skin depth: {skin_depth_low/1000:.2f} km")
    print("-" * 80)
    # --------------------------------------------------------------------------------
    # Parallel forward modeling
    # --------------------------------------------------------------------------------
    n_obs = len(obs)
    Rhoxy = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)
    Phsxy = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)
    Rhoyx = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)
    Phsyx = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)
    Zxy = np.ones((n_sample, n_freq, n_obs), dtype=complex)
    Zyx = np.ones((n_sample, n_freq, n_obs), dtype=complex)

    for ii in range(k):
        start_idx = num_cpus * ii
        end_idx = num_cpus * (ii + 1)
        Rhoxy[start_idx:end_idx, :, :], Phsxy[start_idx:end_idx, :, :], Zxy[start_idx:end_idx, :, :], \
        Rhoyx[start_idx:end_idx, :, :], Phsyx[start_idx:end_idx, :, :], Zyx[start_idx:end_idx, :, :] = \
        func_remote(nza, zn, yn, freq, obs, sig[start_idx:end_idx, :, :], n_sample=num_cpus, mode="TETM")
        print(f"{ii} of {k} finished!")
    time1 = default_timer()
    ray.shutdown()
    # --------------------------------------------------------------------------------
    # Save results to .mat file for deep learning training
    # --------------------------------------------------------------------------------
    print(f"正在保存数据到: {model_name} ...")
    scio.savemat(model_name, {'sig': sig, 'sig_k': sig_k, 'zn': zn, 'yn': yn, 'zn0': zn0, 'yn0': yn0,
                                    'obs': obs, 'freq': freq, 'nza': nza, 'Zxy': Zxy,  'Zyx': Zyx,
                                    'Rhoxy': Rhoxy, 'Phsxy': Phsxy, 'Rhoyx': Rhoyx, 'Phsyx': Phsyx})
    print(f"time using: {time1-time0}s")
    print("Save successful!")
    # --------------------------------------------------------------------------------
    # Visualize model
    # --------------------------------------------------------------------------------
    idx = 0
    fig = plt.figure(figsize=(16, 6))
    # Left plot: full computational domain including air layer and padding
    ax1 = plt.subplot(1, 2, 1)
    Y, Z = np.meshgrid(yn, zn)
    h1 = ax1.pcolormesh(Y / 1e3, Z / 1e3, sig[idx], norm=colors.LogNorm(vmin=1e-4, vmax=1e0),
                        edgecolors=(1, 1, 1, 0.25), linewidths=1, cmap='jet', shading='flat')
    ax1.invert_yaxis()
    core_w = (yn0[-1] - yn0[0]) / 1e3
    core_h = (zn0[-1] - zn0[0]) / 1e3
    core_rect = Rectangle((yn0[0] / 1e3, zn0[0] / 1e3), core_w, core_h, linewidth=1.5, edgecolor='black', facecolor='none', linestyle='-')
    ax1.add_patch(core_rect)
    ax1.set_xlabel('Horizontal distance Y (km)', fontsize=12)
    ax1.set_ylabel('Depth Z (km)', fontsize=12)
    ax1.set_title('Full Model Conductivity Distribution', fontsize=14, fontweight='bold')
    plt.colorbar(h1, ax=ax1, label='Conductivity (S/m)')
    # Right plot: core region (128×64)
    ax2 = plt.subplot(1, 2, 2)
    Y0, Z0 = np.meshgrid(yn0, zn0)
    h2 = ax2.pcolormesh(Y0 / 1e3, Z0 / 1e3, sig_k[idx], norm=colors.LogNorm(vmin=1e-4, vmax=1e0), edgecolors=(1, 1, 1, 0.25), linewidths=1, cmap='jet', shading='flat')
    ax2.invert_yaxis()
    ax2.set_xlabel('Horizontal distance Y (km)', fontsize=12)
    ax2.set_ylabel('Depth Z (km)', fontsize=12)
    ax2.set_title('Core Region Conductivity Distribution', fontsize=14, fontweight='bold')
    plt.colorbar(h2, ax=ax2, label='Conductivity (S/m)')
    plt.tight_layout()
    plt.show()
# ================================================================================
# Program entry point
# ================================================================================
if __name__ == "__main__":
        n_sample = 10000   # number of training samples
        num_cpus = 20   # number of CPU cores for parallel computation
        anomaly_prob = 0.3   # 每个样本添加异常体的概率 (0-1); 约 30% 样本含异常体, 文件名建议带 Abnormal30
        model_name = 'E:/Zhao/Training_dataset/Train_MT2D_64x32_Distance(50km)_Depth(10km)_Fre31_Obs25_10000.mat'  # 输出文件路径（更新文件名）
        main(n_sample, num_cpus, model_name, anomaly_prob=anomaly_prob)
