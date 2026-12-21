
"""
TM-mode field data preprocessing shared by Mamba, Transformer, and U-Net.

Input: 21 frequencies x 21 observed stations x 2 channels [Rhoyx, Phsyx].
Output: 32 x 32 resistivity models.
Exact frequency values are used for positional encoding in Mamba and Transformer.
"""

import numpy as np
import torch
import torch.nn.functional as F
from Utilities import GaussianNormalizer, GaussianNormalizer_out, loadmat_fields

# TM-mode input channels and required data fields
FEILD_TM_COMPONENT_ORDER = ['Rhoyx', 'Phsyx']
FEILD_TM_RHO_CHANNELS = (0,)
FEILD_TM_FIELDS = list(FEILD_TM_COMPONENT_ORDER) + ['sig_k']


def preprocess_feild_tm_inputs(raw: dict, n: int) -> torch.Tensor:
    """Stack TM responses and apply log10 to apparent resistivity."""
    x = torch.tensor(
        np.stack([raw[k][:n] for k in FEILD_TM_COMPONENT_ORDER], axis=-1),
        dtype=torch.float32
    )

    for c in FEILD_TM_RHO_CHANNELS:
        x[..., c] = torch.log10(x[..., c] + 1e-10)

    # Output shape: (n, n_freq, n_obs, 2)
    return x


def preprocess_resistivity_targets(
    sig_k: np.ndarray, target_nz: int, target_ny: int
) -> torch.Tensor:
    """Convert conductivity to log10 resistivity on the target grid."""
    y = torch.tensor(sig_k, dtype=torch.float32)

    # Resample to the target grid if necessary
    if y.shape[1] != target_nz or y.shape[2] != target_ny:
        y = F.interpolate(
            y.unsqueeze(1),
            size=(target_nz, target_ny),
            mode='bilinear',
            align_corners=True
        ).squeeze(1)

    # Convert conductivity to log10 resistivity
    return torch.log10(1.0 / (y + 1e-10))


def read_freq_values(mat_path: str) -> list:
    """Read exact frequency values (Hz) for positional encoding."""
    raw = loadmat_fields(mat_path, ['freq'])
    freq = np.asarray(raw['freq']).flatten().astype(np.float64)

    if freq.size == 0:
        raise ValueError(f"The 'freq' field is empty: {mat_path}")

    return freq.tolist()


def load_and_preprocess_feild_data(
    train_path, val_path, test_path,
    ntrain, nval, ntest, target_nz, target_ny
):
    """Load, preprocess, and normalize TM-mode datasets."""

    # Load training data
    print(f"Loading training data: {train_path}")
    train_raw = loadmat_fields(train_path, FEILD_TM_FIELDS)
    x_train = preprocess_feild_tm_inputs(train_raw, ntrain)
    y_train = preprocess_resistivity_targets(
        train_raw['sig_k'][:ntrain], target_nz, target_ny
    )

    # Load validation data if available
    if val_path and nval > 0:
        print(f"Loading validation data: {val_path}")
        val_raw = loadmat_fields(val_path, FEILD_TM_FIELDS)
        x_val = preprocess_feild_tm_inputs(val_raw, nval)
        y_val = preprocess_resistivity_targets(
            val_raw['sig_k'][:nval], target_nz, target_ny
        )
    else:
        x_val, y_val = x_train[:0], y_train[:0]

    # Load test data
    print(f"Loading test data: {test_path}")
    test_raw = loadmat_fields(test_path, FEILD_TM_FIELDS)
    x_test = preprocess_feild_tm_inputs(test_raw, ntest)
    y_test = preprocess_resistivity_targets(
        test_raw['sig_k'][:ntest], target_nz, target_ny
    )

    # Fit normalizers on training data only to prevent data leakage
    x_normalizer = GaussianNormalizer_out(x_train, flag='Point')
    y_normalizer = GaussianNormalizer(y_train, flag='Point')

    x_train = x_normalizer.encode(x_train)
    x_val = x_normalizer.encode(x_val) if nval > 0 else x_val
    x_test = x_normalizer.encode(x_test)

    y_train = y_normalizer.encode(y_train)
    y_val = y_normalizer.encode(y_val) if nval > 0 else y_val
    y_test = y_normalizer.encode(y_test)

    # Print dataset shapes
    print(f"x_train: {tuple(x_train.shape)}, x_val: {tuple(x_val.shape)}, "
          f"x_test: {tuple(x_test.shape)}")
    print(f"y_train: {tuple(y_train.shape)}, y_val: {tuple(y_val.shape)}, "
          f"y_test: {tuple(y_test.shape)}")

    return x_train, y_train, x_val, y_val, x_test, y_test, x_normalizer, y_normalizer
