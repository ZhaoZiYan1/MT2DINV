"""
2D MT random model generator for field survey geometry.

Generates conductivity models using multiscale Gaussian random fields,
constructs nonuniform grids with air and boundary extensions, and computes
TE and TM forward responses in parallel.

Author: Tuanfu Gui
Date: November 25, 2025
"""
import torch
from Gaussian_Random_Fields import*
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
from timeit import default_timer
from itertools import product
from MT2D_FDM import *
from scipy.optimize import fsolve
# Optional random seeds for reproducibility
# torch.manual_seed(123)
# torch.cuda.manual_seed_all(123)
#np.random.seed(123)
import scipy.io as scio
# Random conductivity model generation
def generate_model(z, y, alpha_l, n_sample, nza, n_freq, size_ky, size_kz, size_o, size_b):
    """
    Generate random conductivity models for 2D MT.
    """
    # 1. Field frequencies and observed stations
    # Load frequencies for survey line L1
    freq_data = scio.loadmat('E:/EFHPN/Inversion/Feild Data/L1_ResPhs/Inversion_Data/Frequencies.mat')
    freq = freq_data['Frequencies']['frequencies'][0, 0].flatten()
    n_freq = len(freq)  # Actual frequency count
    # 21 observed stations at 1 km intervals, centered on the profile
    size_o = 21
    obs_spacing = 1000  # m
    obs_total_width = (size_o - 1) * obs_spacing  # 20 km
    obs_start = -obs_total_width / 2  # -10 km
    obs = obs_start + np.arange(size_o) * obs_spacing  # -10 to +10 km
    print(f"Loaded {n_freq} frequencies: {freq[0]:.3e} ~ {freq[-1]:.3e} Hz")
    print(f"Configured {size_o} observed stations, position range: {obs[0]:.1f} ~ {obs[-1]:.1f} m")
    print(f"Station spacing: {obs_spacing} m, left buffer: {obs_start} m, right buffer: {20000 - obs[-1]} m")
    print('Frequencies:', freq)
    print('Station positions:', obs)
    # 2. Vertical grid (depth)
    z_air = -np.geomspace(50, 100000, nza+1)[::-1]
    # Core-region depth grid
    z_total, z_first = 5000, 10

    def equation(r):
        return z_first * (r ** size_kz - 1) / (r - 1) - z_total

    r_z = fsolve(equation, 1.1)[0]
    zn0 = np.zeros(size_kz + 1)
    for i in range(size_kz): zn0[i + 1] = zn0[i] + z_first * r_z ** i

    z_bottom = np.geomspace(zn0[-1], 200000, size_b + 1)[1:]
    zn = np.concatenate([z_air, zn0, z_bottom])
    len_z = len(zn) - 1
    print('z_air', z_air.shape)
    print('zn0', zn0.shape)
    print('z_bottom', z_bottom.shape)
    print('zn', zn.shape)
    # 3. Horizontal grid
    y_total = 20000
    yn0 = np.linspace(-y_total / 2, y_total / 2, size_ky + 1)
    y_left = -np.geomspace(-yn0[0] + 1000, 80000, size_b + 1)[::-1]
    y_right = np.geomspace(yn0[-1] + 1000, 80000, size_b + 1)

    yn = np.concatenate([y_left, yn0, y_right])
    len_y = len(yn) - 1
    print('y_left', y_left.shape)
    print('yn0', yn0.shape)
    print('y_right', y_right.shape)
    print('yn', yn.shape)
    # 4. Core-region cell indices
    # Cell i lies between nodes i and i+1; the first core cell starts at len(y_left).

    idx_core_start = len(y_left)  # First core cell
    n_core_cells = len(yn0) - 1  # Number of core cells
    idx_core_end = idx_core_start + n_core_cells  # Exclusive end index


    # 5. Uniform grid and interpolation
    z_core_min, z_core_max = zn0[0], zn0[-1]
    y_core_min, y_core_max = yn0[0], yn0[-1]

    min_dz, min_dy = np.min(np.diff(zn0)), np.min(np.diff(yn0))
    nz_uni = min(int((z_core_max - z_core_min) / (min_dz * 0.5)) + 1, 256)
    ny_uni = min(int((y_core_max - y_core_min) / (min_dy * 0.5)) + 1, 512)

    z_uniform = np.linspace(z_core_min, z_core_max, nz_uni)
    y_uniform = np.linspace(y_core_min, y_core_max, ny_uni)
    z_uniform_centers = (z_uniform[:-1] + z_uniform[1:]) / 2
    y_uniform_centers = (y_uniform[:-1] + y_uniform[1:]) / 2

    # Precompute target cell centers
    zn0_centers = (zn0[:-1] + zn0[1:]) / 2
    yn0_centers = (yn0[:-1] + yn0[1:]) / 2
    Z_query, Y_query = np.meshgrid(zn0_centers, yn0_centers, indexing='ij')
    query_points = np.column_stack([Z_query.ravel(), Y_query.ravel()])

    # 6. Generate random samples
    model = np.full((n_sample, len_z, len_y), -2.0, dtype=np.float32)

    for ii in range(n_sample):
        # A. Generate multiscale random fields
        model_uniform = np.zeros((nz_uni - 1, ny_uni - 1))
        for alpha in alpha_l:
            model_temp0 = gaussian_random_field(alpha=alpha, shape=(nz_uni - 1, ny_uni - 1), mode='bound', set_1=-3.0, set_2=0)
            model_uniform += model_temp0

        # B. Smooth and normalize
        min0, max0 = np.min(model_temp0), np.max(model_temp0)
        model_uniform = gaussian_filter(model_uniform, sigma=4) / len(alpha_l)
        min1, max1 = np.min(model_uniform), np.max(model_uniform)
        if max1 > min1:
            model_uniform = (model_uniform - min1) * ((max0 - min0) / (max1 - min1)) + min0

        # C. Interpolate onto the core grid
        interpolator = RegularGridInterpolator((z_uniform_centers, y_uniform_centers), model_uniform, method='linear', bounds_error=False, fill_value=None)
        model0 = interpolator(query_points).reshape(size_kz, size_ky)
        model0 = gaussian_filter(model0, sigma=1.5)

        model[ii, nza:nza + size_kz, idx_core_start:idx_core_end] = model0

        # D. Smooth transitions over five boundary cells
        pad = 5

        def get_weight(k, total_pad):
            return 1.0 - (k + 1) / (total_pad + 1)

        # Left boundary, moving outward from the first core column
        edge_val_left = model[ii, nza:nza + size_kz, idx_core_start]
        limit_left = min(pad, idx_core_start)

        for k in range(limit_left):
            w = get_weight(k, pad)
            idx = idx_core_start - 1 - k
            model[ii, nza:nza + size_kz, idx] = edge_val_left * w + (-2) * (1 - w)

        # Right boundary, moving outward from the last core column
        edge_val_right = model[ii, nza:nza + size_kz, idx_core_end - 1]
        limit_right = min(pad, len_y - idx_core_end)

        for k in range(limit_right):
            w = get_weight(k, pad)
            idx = idx_core_end + k
            model[ii, nza:nza + size_kz, idx] = edge_val_right * w + (-2) * (1 - w)

        # Bottom boundary
        y_trans_start = max(0, idx_core_start - pad)
        y_trans_end = min(len_y, idx_core_end + pad)
        edge_val_bottom = model[ii, nza + size_kz - 1, y_trans_start:y_trans_end]
        limit_bottom = min(pad, len_z - (nza + size_kz))

        for k in range(limit_bottom):
            w = get_weight(k, pad)
            row_idx = nza + size_kz + k
            model[ii, row_idx, y_trans_start:y_trans_end] = edge_val_bottom * w + (-2) * (1 - w)

        if (ii + 1) % 10 == 0: print(f"  Progress: {ii + 1}/{n_sample}")

    # 7. Air layer and conductivity conversion
    model[:, :nza, :] = -9.0  # Air layer (log10 conductivity)
    model = 10 ** model  # Convert to linear conductivity
    model_k = model[:, nza:nza + size_kz, idx_core_start:idx_core_end]  # Extract core region

    return zn, yn, freq, obs, model, zn0, yn0, model_k

# Model generation and forward modeling
def main(n_sample, num_cpus, model_name):
    """
    Generate random models, compute TE/TM responses, and save and visualize the results.
    """
    # Model configuration (32 x 32 core grid)
    np_dtype = np.float64
    # Physical dimensions
    z = 5e3                 # Core-region depth: 5 km
    y = 10e3                 # Core-region half-width: 10 km
    # Grid configuration
    nza = 10                 # Air-layer grid parameter
    size_b = 10              # Boundary extension grid parameter (left/right/bottom)
    size_ky = 32            # Horizontal core cells
    size_kz = 32             # Vertical core cells
    # Observation configuration
    n_freq = 21              # Number of frequencies
    size_o = 21              # Number of observed stations
    # Spectral exponents control random-field smoothness and multiscale structure
    alpha_l = [3.0, 4.0, 5.0, 6.0, 7.0]

    # Generate conductivity models
    # Adjust sample count to a multiple of the CPU batch size
    k = int(n_sample / num_cpus)
    n_sample = int(k * num_cpus)
    zn, yn, freq, obs, sig, zn0, yn0, sig_k = generate_model(z, y, alpha_l, n_sample, nza, n_freq, size_ky, size_kz, size_o, size_b)
    # Initialize parallel computing
    time0 = default_timer()
    if ray.is_initialized():
        ray.shutdown()
    ray.init(num_cpus=num_cpus)
    # Skin depth check
    # Skin depth (m): 503 * sqrt(resistivity (ohm*m) / frequency (Hz))
    alpha0 = 1     # Skin depth multiplier
    skin_depth_high = 503 * alpha0 * np.sqrt(1.0 / np.mean(sig_k) / freq[0])  # High-frequency skin depth (m)
    skin_depth_low = 503 * alpha0 * np.sqrt(1.0 / np.mean(sig_k) / freq[-1])  # Low-frequency skin depth (m)
    print(f"High frequency ({freq[0]:.3f} Hz) skin depth: {skin_depth_high/1000:.2f} km")
    print(f"Low frequency ({freq[-1]:.3f} Hz) skin depth: {skin_depth_low/1000:.2f} km")
    print("-" * 80)
    # Parallel forward modeling
    n_obs = len(obs)
    # Preallocate response arrays
    Rhoxy = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)   # TE apparent resistivity
    Phsxy = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)    # TE phase
    Rhoyx = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)   # TM apparent resistivity
    Phsyx = np.ones((n_sample, n_freq, n_obs), dtype=np_dtype)    # TM phase
    Zxy = np.ones((n_sample, n_freq, n_obs), dtype=complex)         # TE impedance
    Zyx = np.ones((n_sample, n_freq, n_obs), dtype=complex)         # TM impedance
    
    # Compute responses in parallel batches
    for ii in range(k):
        start_idx = num_cpus * ii
        end_idx = num_cpus * (ii + 1)
        # Compute both TE and TM responses using MT2D_FDM
        Rhoxy[start_idx:end_idx, :, :], Phsxy[start_idx:end_idx, :, :], Zxy[start_idx:end_idx, :, :], \
        Rhoyx[start_idx:end_idx, :, :], Phsyx[start_idx:end_idx, :, :], Zyx[start_idx:end_idx, :, :] = \
        func_remote(nza, zn, yn, freq, obs, sig[start_idx:end_idx, :, :], n_sample=num_cpus,mode="TETM")
        print(f"{ii} of {k} finished!")
    time1 = default_timer()
    ray.shutdown()
    # Save model parameters and responses to a MAT file
    print(f"Saving data to: {model_name} ...")
    scio.savemat(model_name, {'sig': sig, 'sig_k': sig_k, 'zn': zn, 'yn': yn, 'zn0': zn0, 'yn0': yn0,
                                    'obs': obs, 'freq': freq, 'nza': nza, 'Zxy': Zxy,  'Zyx': Zyx,
                                    'Rhoxy': Rhoxy, 'Phsxy': Phsxy, 'Rhoyx': Rhoyx, 'Phsyx': Phsyx })
    print(f"time using: {time1-time0}s")
    print("Data saved successfully!")
    # Model visualization
    idx = 0  # First sample
    fig = plt.figure(figsize=(16, 6))
    # Full model, including air and boundary extensions
    ax1 = plt.subplot(1, 2, 1)
    Y, Z = np.meshgrid(yn, zn)  # Grid nodes
    h1 = ax1.pcolormesh(Y / 1e3, Z / 1e3, sig[idx], norm=colors.LogNorm(vmin=1e-3, vmax=1e0),
                        edgecolors=(1, 1, 1, 0.25), linewidths=1, cmap='jet', shading='flat')
    ax1.invert_yaxis()  # Display depth increasing downward
    # Outline the core region
    core_w = (yn0[-1] - yn0[0]) / 1e3
    core_h = (zn0[-1] - zn0[0]) / 1e3
    core_rect = Rectangle((yn0[0] / 1e3, zn0[0] / 1e3), core_w, core_h, linewidth=1.5, edgecolor='black', facecolor='none', linestyle='-')
    ax1.add_patch(core_rect)

    ax1.set_xlabel('Horizontal distance Y (km)', fontsize=12)
    ax1.set_ylabel('Depth Z (km)', fontsize=12)
    ax1.set_title(f'Full model (with extensions) - Sample {idx}', fontsize=14, fontweight='bold')
    plt.colorbar(h1, ax=ax1, label='Conductivity (S/m)')

    # Core-region detail
    ax2 = plt.subplot(1, 2, 2)
    Y0, Z0 = np.meshgrid(yn0, zn0)
    h2 = ax2.pcolormesh(Y0 / 1e3, Z0 / 1e3, sig_k[idx], norm=colors.LogNorm(vmin=1e-3, vmax=1e0),
                        edgecolors=(1, 1, 1, 0.25), linewidths=1, cmap='jet', shading='flat')
    ax2.invert_yaxis()
    ax2.set_xlabel('Horizontal distance Y (km)', fontsize=12)
    ax2.set_ylabel('Depth Z (km)', fontsize=12)
    ax2.set_title('Core region (ROI)', fontsize=14, fontweight='bold')
    plt.colorbar(h2, ax=ax2, label='Conductivity (S/m)')

    plt.tight_layout()
    plt.show()

    print("\nVisualization:")
    print("  - Left: Full model, including air and boundary extensions")
    print("  - Right: Core-region conductivity on the nonuniform grid")
# Entry point
if __name__ == "__main__":
        n_sample = 10000   # Training samples
        num_cpus = 20   # CPU cores for parallel processing
        model_name = 'E:/Zhao/Training_dataset/Train_MT2D_32x32_Fre21_Obs21_10000.mat'  # Output file
        main(n_sample, num_cpus, model_name)
