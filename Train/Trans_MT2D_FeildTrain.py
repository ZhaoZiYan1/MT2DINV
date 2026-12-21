"""
Transformer training for 2D MT inversion (field observation configuration, TM mode).

Input: 21 frequencies (320 to 0.0092 Hz) x 21 observed stations (1 km spacing)
       x 2 TM channels [Rhoyx, Phsyx].
Target: 32 x 32 grid (20 km wide and 5 km deep), normalized log10 resistivity.
Training models: Gaussian random fields without embedded anomalies.
Exact frequency values are read from the dataset for positional encoding.

The feature fusion module and FPN decoder follow the Mamba architecture;
row/column multi-head self-attention and FFN replace the Spatial Mamba encoder.
The FFN expansion ratio is selected by binary search to approximately match
the Mamba encoder parameter count (expand=2 or 4), or specified manually.

Generate the required datasets using MT2D_Model_Feild.py before training.
Checkpoints and logs are saved to ../Model and ../Log, respectively.
Default --expand 4: TransFeild; --expand 2: TransFeildAlignE2.

"""
import argparse
import os
import sys
import time
# Resolve project paths independently of the working directory
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import matplotlib
matplotlib.use('Agg')  # Headless plotting
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
# Import the network, loss functions, and shared TM preprocessing
from Trans_MT2D_Inversion import (TransMT2DInversion, SpatialTransformerEncoder,
                                  _sobel_kernels, build_param_groups, count_parameters,
                                  edge_loss, edge_weighted_l1)
from Feild_TM_Data import load_and_preprocess_feild_data, read_freq_values
from Utilities import GaussianNormalizer, GaussianNormalizer_out
# ==================================================
# Random seeds and acceleration settings
# ==================================================
torch.manual_seed(123)
np.random.seed(123)
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ==================================================
# Training protocol
# ==================================================
PROTOCOL = dict(
    # Field observation configuration
    ntrain=10000, nval=1000, ntest=1000,
    target_nz=32, target_ny=32,
    n_freq=21, n_obs=21, n_comp=2,
    # Frequency range fallback when exact frequency values are unavailable
    freq_range=(0.0092, 320.0), freq_descending=True,
    # Network dimensions
    d_model=128, n_layers=2,
    fpn_base_channels=64,
    # Training hyperparameters
    batch_size=20, learning_rate=1e-4, weight_decay=1e-4,
    epochs=200, warmup_epochs=5, patience=15, min_delta=5e-4,
    use_amp=True, loss_type='l1_edge',
    edge_weight_alpha=3.0, edge_tau_quantile=0.9,
)
# ==================================================
# Encoder capacity matching by binary search
# ==================================================
# Reference Mamba encoder parameter counts (d_model=128, two layers, d_state=16).
# Update these constants if the unidirectional Mamba encoder configuration changes.
# The encoder parameter count is independent of the number of MT input channels.

MAMBA_ENCODER_PARAMS = {2: 532_736, 4: 998_656}

def matched_mlp_ratio(d_model: int, n_layers: int, expand: int) -> float:
    """Find an FFN expansion ratio that approximately matches the Mamba encoder parameter count.
    Reference ratios: expand=2 -> 2.38; expand=4 -> 7.10."""
    target = MAMBA_ENCODER_PARAMS[expand]
    lo, hi = 1.0, 16.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if count_parameters(SpatialTransformerEncoder(d_model, n_layers, d_model // 32, mid)) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

# ==================================================
# Observed frequency values
# ==================================================
def resolve_freq_values(train_path):
    """Read exact frequencies for positional encoding; allow fallback only for --dry-run."""

    try:
        freq_values = read_freq_values(train_path)
        print(f"Observed frequencies: {len(freq_values)}, {freq_values[0]:.4g} ~ {freq_values[-1]:.4g} Hz "
              f"({'descending' if freq_values[0] > freq_values[-1] else 'ascending'})")
        return freq_values
    except Exception as e:
        print(f"[Warning] Failed to read observed frequencies ({e})")
        print(f"[Warning] Falling back to logarithmically spaced frequencies from freq_range for --dry-run only.")
        print(f"[Warning] Generate training data using MT2D_Model_Feild.py with the 'freq' field before training.")
        return None

# ==================================================
# Loss functions
# ==================================================
def compute_loss(outputs, targets, sobel_x, sobel_y, loss_type, edge_alpha=3.0, edge_tau=0.9):
    """
    Compute the selected loss:
    'l1_edge'          = L1 + 0.2*Sobel (default)
    'mse'              = MSE
    'weighted_l1_edge' = gradient-weighted L1 + 0.2*Sobel (emphasizes anomaly boundaries)
    """
    if loss_type == 'l1_edge':
        return F.l1_loss(outputs, targets) + 0.2 * edge_loss(outputs, targets, sobel_x, sobel_y)
    elif loss_type == 'mse':
        return F.mse_loss(outputs, targets)
    elif loss_type == 'weighted_l1_edge':
        return edge_weighted_l1(outputs, targets, sobel_x, sobel_y, alpha=edge_alpha, tau_quantile=edge_tau) \
               + 0.2 * edge_loss(outputs, targets, sobel_x, sobel_y)
    raise ValueError(f"Unknown loss_type: {loss_type}")

def evaluate(model, data_iter, sobel_x, sobel_y, use_amp=False, loss_type='mse', edge_alpha=3.0, edge_tau=0.9):
    # Evaluate using the training loss and AMP settings
    model.eval()
    losses = []
    with torch.no_grad():
        for inputs, targets in data_iter:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                outputs = model(inputs)
                loss = compute_loss(outputs, targets, sobel_x, sobel_y, loss_type, edge_alpha, edge_tau)
            losses.append(loss.float())
    return torch.stack(losses).mean().item()

# ==================================================
# Loss curve plotting
# ==================================================
def plot_loss_curves(train_losses, val_losses, learning_rates, best_epoch, save_path, tag='', test_losses=None):
    # Dual y-axes: loss (log scale) and learning rate
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(epochs, train_losses, 'b-', label='Train loss')
    ax1.plot(epochs, val_losses, 'r-', label='Val loss')
    if test_losses:
        ax1.plot(epochs, test_losses, 'm-', alpha=0.8, label='Test loss')
    if best_epoch and best_epoch <= len(train_losses):
        ax1.axvline(best_epoch, color='g', linestyle='--', alpha=0.7, label=f'Best epoch ({best_epoch})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_yscale('log')
    ax1.grid(alpha=0.3)
    ax1.legend(loc='center right')
    ax2 = ax1.twinx()
    ax2.plot(epochs, learning_rates, 'g:', alpha=0.6, label='Learning rate')
    ax2.set_ylabel('Learning rate')
    ax2.legend(loc='upper right')
    fig.suptitle(f'{tag} MT2D Inversion Training Curves (Feild TM)')
    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)

# ==================================================
# Training entry point
# ==================================================
def run_training(expand: int = 4, mlp_ratio=None, dry_run: bool = False):
    """
    Args:
        expand: Reference Mamba expansion factor for capacity matching (default: 4).
                Output tags: TransFeild (4) or TransFeildAlignE2 (2).
        mlp_ratio: FFN expansion ratio; None selects automatic capacity matching.
        dry_run: Build the model and print its configuration without loading data or training.
    """
    tag = 'TransFeild'
    P = PROTOCOL
    # Dataset paths
    train_path = os.path.join(ROOT, "Training_dataset", "Train_MT2D_32x32_Fre21_Obs21_10000_Noise0-5%.mat")
    val_path = os.path.join(ROOT, "Training_dataset", "Validate_MT2D_32x32_Fre21_Obs21_1000_Noise0-5%.mat")
    test_path = os.path.join(ROOT, "Training_dataset", "Test_MT2D_32x32_Fre21_Obs21_1000_Noise0-5%.mat")
    # Match the Transformer encoder capacity to Mamba
    if mlp_ratio is None:
        attention_mlp_ratio = matched_mlp_ratio(P['d_model'], P['n_layers'], expand)
        aligned_note = 'Automatically matched to the Mamba encoder parameter count'
    else:
        attention_mlp_ratio = float(mlp_ratio)
        aligned_note = 'Manually specified (not capacity-matched)'
    # Use separate output tags for non-default capacity matching
    if expand != 4:
        tag = tag + f'AlignE{expand}'
    # Read exact frequencies for positional encoding
    freq_values = resolve_freq_values(train_path)
    # Save model configuration for reconstruction during prediction
    model_config = {
        'n_freq': P['n_freq'], 'n_obs': P['n_obs'], 'n_comp': P['n_comp'],
        'target_nz': P['target_nz'], 'target_ny': P['target_ny'],
        'd_model': P['d_model'], 'n_layers': P['n_layers'],
        'freq_range': P['freq_range'], 'freq_descending': P['freq_descending'],
        'freq_values': freq_values,
        'fpn_base_channels': P['fpn_base_channels'],
        'n_heads': P['d_model'] // 32,          # Head dimension: 32
        'mlp_ratio': attention_mlp_ratio,
        'aligned_to_expand': expand}            # Capacity-matching metadata
    if dry_run:
        model = TransMT2DInversion(**{k: v for k, v in model_config.items() if k != 'aligned_to_expand'})
        print(f"[dry-run] Transformer-only field TM variant ({tag}): no CNN branch")
        print(f"[dry-run] Encoder=attention, CNN branch=False, mlp_ratio={attention_mlp_ratio:.4f} "
              f"({aligned_note}), reference Mamba expand={expand}, input channels=[Rhoyx, Phsyx] (TM)")
        print(f"[dry-run] Context encoder parameters: {count_parameters(model.context_encoder):,} | "
              f"Target Mamba encoder (expand={expand}): {MAMBA_ENCODER_PARAMS[expand]:,} | "
              f"Total parameters: {count_parameters(model):,}")
        print(f"[dry-run] Outputs: ../Model/{tag}_MT2D_Best_nz{P['target_nz']}_ny{P['target_ny']}.pth | "
              f"../Log/{tag}_MT2D_Loss_log.csv + {tag}_MT2D_LossCurves_nz{P['target_nz']}_ny{P['target_ny']}.png")
        return
    if freq_values is None:
        print("Observed frequencies are missing. Training cannot start (see warnings above). Exiting.")
        return
    # Unpack training parameters
    ntrain, nval, ntest = P['ntrain'], P['nval'], P['ntest']
    target_nz, target_ny = P['target_nz'], P['target_ny']
    batch_size, learning_rate, weight_decay = P['batch_size'], P['learning_rate'], P['weight_decay']
    epochs, warmup_epochs = P['epochs'], P['warmup_epochs']
    patience, min_delta = P['patience'], P['min_delta']
    use_amp, loss_type = P['use_amp'], P['loss_type']
    edge_weight_alpha, edge_tau_quantile = P['edge_weight_alpha'], P['edge_tau_quantile']
    # Print training configuration
    print("=" * 60)
    print("2D MT inversion training: Transformer-only (field configuration, TM mode only)")
    print(f"Network configuration (encoder=attention, CNN branch=False, mlp_ratio={attention_mlp_ratio:.4f} "
          f"({aligned_note}), reference Mamba expand={expand}, n_comp=2)")
    print("Controlled comparison: same training protocol as the synthetic-data version; field geometry: 32x32/Fre21/Obs21/TM")
    print("=" * 60)
    print(f"Training samples: {ntrain}, validation samples: {nval}, test samples: {ntest}")
    print(f"Target resolution: {target_nz} x {target_ny}")
    print(f"Batch size: {batch_size}, learning rate: {learning_rate}, epochs: {epochs}")
    print(f"Early stopping patience: {patience}, AMP: {use_amp}, loss: {loss_type}")
    print("=" * 60)
    # Load and preprocess TM data
    try:
        (x_train, y_train, x_val, y_val, x_test, y_test,
         x_normalizer, y_normalizer) = load_and_preprocess_feild_data(
            train_path, val_path, test_path, ntrain, nval, ntest, target_nz, target_ny)
    except Exception as e:
        print(f"Data loading failed: {e}")
        print("Generate training data using MT2D_Model_Feild.py and verify the dataset paths.")
        return
    # DataLoaders (num_workers=0 for Windows compatibility)
    data_iter_train = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    data_iter_val = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    data_iter_test = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    # Initialize the model
    print(f"\nCreating {tag} MT inversion model...")
    model = TransMT2DInversion(**{k: v for k, v in model_config.items() if k != 'aligned_to_expand'}).to(device)
    print(f"Context encoder parameters: {count_parameters(model.context_encoder):,} | Total model parameters: {count_parameters(model):,}")
    # Output directories
    MODEL_DIR = os.path.join(ROOT, "Model")
    LOG_DIR = os.path.join(ROOT, "Log")
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    loss_fig_path = os.path.join(LOG_DIR, f"{tag}_MT2D_LossCurves_nz{target_nz}_ny{target_ny}.png")
    # Optimizer, learning rate scheduler, and AMP
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    x_normalizer.to(device)
    y_normalizer.to(device)
    sobel_x, sobel_y = _sobel_kernels(device)
    # Training logs and best-model checkpoint
    log_filename = os.path.join(LOG_DIR, f'{tag}_MT2D_Loss_log.csv')
    log_header = "epoch,train_loss,val_loss,test_loss,learning_rate,time_sec\n"
    if os.path.isfile(log_filename):
        with open(log_filename) as f:
            if f.readline() != log_header:
                backup = log_filename.replace('.csv', '_old.csv')
                try:
                    os.replace(log_filename, backup)
                    print(f"Previous log format differs; backup saved to: {backup}")
                except PermissionError:
                    log_filename = log_filename.replace('.csv', time.strftime('_%Y%m%d_%H%M%S.csv'))
                    print(f"Previous log is in use and cannot be backed up. Using: {log_filename}")
    if not os.path.isfile(log_filename):
        with open(log_filename, 'w') as f:
            f.write(log_header)
    model_save_path = os.path.join(MODEL_DIR, f"{tag}_MT2D_Best_nz{target_nz}_ny{target_ny}.pth")

    def save_best_model(path, epoch):
        torch.save({'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': avg_val_loss,
                    'x_normalizer_mean': x_normalizer.mean,
                    'x_normalizer_std': x_normalizer.std,
                    'y_normalizer_mean': y_normalizer.mean,
                    'y_normalizer_std': y_normalizer.std,
                    'model_config': model_config,}, path)

    # Training loop
    print("\nStarting training...")
    print("=" * 80)
    train_losses, val_losses, test_losses, learning_rates = [], [], [], []
    best_val_loss = float('inf')
    best_epoch = 0
    early_stop_counter = 0
    total_start_time = time.time()
    for epoch in range(epochs):
        epoch_start_time = time.time()
        # Linear learning rate warmup
        if epoch < warmup_epochs:
            warmup_lr = learning_rate * (epoch + 1) / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
            current_lr = warmup_lr
        else:
            current_lr = optimizer.param_groups[0]['lr']
        # Training
        model.train()
        batch_losses = []
        for inputs, targets in data_iter_train:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                outputs = model(inputs)
                loss = compute_loss(outputs, targets, sobel_x, sobel_y, loss_type, edge_weight_alpha, edge_tau_quantile)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            batch_losses.append(loss.detach())
        avg_train_loss = torch.stack(batch_losses).mean().item()
        train_losses.append(avg_train_loss)
        learning_rates.append(current_lr)
        # Validation and test evaluation without parameter updates
        avg_val_loss = evaluate(model, data_iter_val, sobel_x, sobel_y, use_amp, loss_type, edge_weight_alpha, edge_tau_quantile)
        val_losses.append(avg_val_loss)
        avg_test_loss = evaluate(model, data_iter_test, sobel_x, sobel_y, use_amp, loss_type, edge_weight_alpha, edge_tau_quantile)
        test_losses.append(avg_test_loss)
        # Cosine annealing after warmup
        if epoch >= warmup_epochs:
            scheduler.step()
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch: {epoch + 1}/{epochs} | Train: {avg_train_loss:.6f} | "
              f"Val: {avg_val_loss:.6f} | Test: {avg_test_loss:.6f} | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.2f}s")
        with open(log_filename, 'a') as f:
            f.write(f"{epoch + 1},{avg_train_loss:.6f},{avg_val_loss:.6f},"
                    f"{avg_test_loss:.6f},{current_lr:.6f},{epoch_time:.2f}\n")
        if (epoch + 1) % 10 == 0:
            plot_loss_curves(train_losses, val_losses, learning_rates, best_epoch, loss_fig_path, tag, test_losses)
        # Early stopping and best-model checkpoint
        if avg_val_loss < best_val_loss - min_delta:
            best_val_loss = avg_val_loss
            best_epoch = epoch + 1
            early_stop_counter = 0
            save_best_model(model_save_path, epoch + 1)
            print(f"Validation loss improved. Best model saved to: {model_save_path}")
        else:
            early_stop_counter += 1
            print(f"Validation loss did not improve ({early_stop_counter}/{patience})")
            if early_stop_counter >= patience:
                print(f"No improvement for {patience} consecutive epochs. Early stopping triggered.")
                break
    # Evaluate the best model on the test set
    total_time = time.time() - total_start_time
    plot_loss_curves(train_losses, val_losses, learning_rates, best_epoch, loss_fig_path, tag, test_losses)
    print(f"Loss curves saved to: {loss_fig_path}")
    checkpoint = torch.load(model_save_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss = evaluate(model, data_iter_test, sobel_x, sobel_y, use_amp, loss_type, edge_weight_alpha, edge_tau_quantile)
    print("=" * 80)
    print("Training completed!")
    print(f"Total training time: {total_time:.2f}s ({total_time / 60:.1f} min), epochs completed: {len(train_losses)}, best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Test loss (best model): {test_loss:.6f}")
    print("=" * 80)
    print(f"Best model: {model_save_path}")
    print(f"Training log: {log_filename}")
    print(f"Loss curves: {loss_fig_path}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Transformer-only 2D MT inversion training (field configuration, TM mode only)')
    parser.add_argument('--expand', type=int, default=4, choices=(2, 4),
                        help='Reference Mamba encoder expansion factor for capacity matching, default: 4 (tag=TransFeild); '
                             '2 matches the expand=2 reference (tag=TransFeildAlignE2)')
    parser.add_argument('--mlp-ratio', type=float, default=None,
                        help='Manually specify the FFN expansion ratio (default: None, automatic capacity matching)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Build the model and print configuration, parameter counts, and output filenames without loading data or training')
    args = parser.parse_args()
    run_training(expand=args.expand, mlp_ratio=args.mlp_ratio, dry_run=args.dry_run)
