# IMPLEMENTATION PLAN — Self-Supervised Spectral Foundation Model

> **Version:** 2.0 | **Date:** 2026-10-28 | **Status:** APPROVED FOR IMPLEMENTATION

---

## 1. Repository Architecture

```
Self-Supervised-SFM-for-Multi-Gas-FTIR-Sensing/
├── PROJECT_SPEC.md                # What we build and why
├── IMPLEMENTATION_PLAN.md         # How we build it (this file)
├── PROJECT_STATE.md               # Living state tracker
├── README.md                      # Setup and usage instructions
├── requirements.txt               # Pinned dependencies
├── environment.yml                # Conda environment (optional)
├── .gitignore
├── configs/
│   └── default.yaml               # All hyperparameters and paths
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py             # HDF5 dataset class, lazy loading
│   │   ├── split.py               # Group-aware train/val/test splitter
│   │   ├── preprocessing.py       # SpectralNormalizer, absorbance conversion
│   │   └── distortions.py         # Test-time synthetic distortions
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoder.py             # SpectralTransformerEncoder
│   │   ├── mae.py                 # MaskedSpectralAutoencoder
│   │   ├── heads.py               # GasDetectionHead, ConcentrationRegressionHead
│   │   ├── downstream.py          # DownstreamModel (frozen encoder + heads)
│   │   └── plsr.py                # PLSRBaseline wrapper
│   ├── training/
│   │   ├── __init__.py
│   │   ├── pretrain.py            # MAE pretraining loop
│   │   ├── finetune.py            # Downstream head training loop
│   │   └── evaluate.py            # Unified evaluation engine
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── embeddings.py          # t-SNE/UMAP computation
│   │   ├── reconstruction.py      # Reconstruction overlay plots
│   │   └── report.py              # HTML report generator
│   └── llm/
│       ├── __init__.py
│       └── explainer.py           # LLM-based prediction explainer
├── scripts/
│   ├── run_pretrain.py            # Entry: self-supervised pretraining
│   ├── run_downstream.py          # Entry: downstream head training
│   ├── run_plsr.py                # Entry: PLSR baseline
│   ├── run_evaluate.py            # Entry: evaluation + distortion tests
│   └── generate_report.py         # Entry: HTML report generation
├── tests/
│   ├── test_dataset.py
│   ├── test_split.py
│   ├── test_preprocessing.py
│   ├── test_encoder.py
│   ├── test_mae.py
│   ├── test_heads.py
│   ├── test_distortions.py
│   └── test_plsr.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_results_analysis.ipynb
└── outputs/                       # .gitignore'd
    ├── checkpoints/
    ├── predictions/
    ├── metrics/
    └── report/
```

---

## 2. Configuration Schema (`configs/default.yaml`)

```yaml
# ─── Data ───────────────────────────────────────────────────────────────────
data:
  data_dir: "Internship_Spectra_3M/data"
  components_path: "Internship_Spectra_3M/components.json"
  num_channels: 257
  split_seed: 42
  split_ratios: [0.8, 0.1, 0.1]        # train / val / test by group_id
  labeled_fraction: 0.10                 # fraction of labeled train data for downstream
  labeled_seed: 42                       # seed for labeled subset sampling
  representation: "transmittance"        # "transmittance" | "absorbance"
  absorbance_clip_min: 1.0e-6           # floor for T before -log10(T)
  num_workers: 4
  pin_memory: true
  prefetch_factor: 2

# ─── Model ──────────────────────────────────────────────────────────────────
model:
  encoder:
    num_channels: 257
    patch_size: 1                        # 1 = channel-level tokens; 4 or 8 for patch-level
    embed_dim: 128
    num_heads: 4
    num_layers: 4
    ffn_dim: 512
    dropout: 0.1
    activation: "gelu"
  mae:
    mask_ratio: 0.25                     # fraction of VALID channels to mask
    min_unmasked_fraction: 0.50          # ensure ≥50% of valid channels remain
    decoder_layers: 1
    decoder_dim: 64
    decoder_heads: 2
    aux_loss_weight: 0.01               # weight for unmasked reconstruction regularization
  detection_head:
    hidden_dim: 256
    dropout: 0.1
    num_classes: 5336                    # or top-K; set dynamically from components.json
    pos_weight_cap: 100.0               # max positive weight for BCE
  regression_head:
    hidden_dim: 256
    dropout: 0.1
    num_classes: 5336
    target_transform: "log10_plus1"     # "log10_plus1" | "raw" | "log_natural"
    loss: "huber"                        # "huber" | "mse"
    huber_delta: 1.0

# ─── Training ───────────────────────────────────────────────────────────────
training:
  pretrain:
    batch_size: 512
    lr: 1.0e-4
    weight_decay: 0.05
    betas: [0.9, 0.95]
    epochs: 50
    warmup_epochs: 5
    scheduler: "cosine"
    grad_clip_norm: 1.0
    mixed_precision: true
    early_stopping_patience: 10
    checkpoint_every: 5                  # save every N epochs
    log_every: 100                       # log every N steps
  downstream:
    batch_size: 256
    lr: 1.0e-3
    weight_decay: 0.01
    betas: [0.9, 0.999]
    epochs: 30
    warmup_epochs: 2
    scheduler: "cosine"
    early_stopping_patience: 10
    freeze_encoder: true
    detection_loss_weight: 1.0
    regression_loss_weight: 1.0
  from_scratch:
    # Inherits downstream config but with freeze_encoder: false
    freeze_encoder: false
    lr: 3.0e-4                           # lower LR for end-to-end training
    epochs: 50
  finetune:
    # SFM-finetuned variant: unfreeze encoder with low LR
    freeze_encoder: false
    encoder_lr: 1.0e-5                   # 10× lower than head LR
    head_lr: 1.0e-3
    epochs: 20
  plsr:
    max_components: 50
    cv_folds: 5
    top_k_gases: 50                      # train per-gas PLSR for top-K most frequent

# ─── Evaluation ─────────────────────────────────────────────────────────────
evaluation:
  distortions:
    noise_snr: [500, 1000, 2000, 3000]
    drift_degrees: [1, 2, 3]
    drift_amplitudes: [0.01, 0.03, 0.05]
    shift_channels: [1, 2, 3]
    dropout_fractions: [0.05, 0.10, 0.20]
  data_efficiency_fractions: [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
  num_seeds: 3
  embedding_samples: 5000               # number of test samples for t-SNE/UMAP
  reconstruction_examples: 10           # number of spectra for reconstruction plots

# ─── LLM Explainer ─────────────────────────────────────────────────────────
llm:
  provider: "openai"                     # "openai" | "anthropic" | "local"
  model: "gpt-4o"
  temperature: 0.3
  max_tokens: 500
  num_examples: 10                       # number of predictions to explain
  system_prompt: |
    You are a spectroscopy expert. Given predicted gas identities, concentrations,
    and confidence scores from an FTIR spectrum analysis, provide a concise
    natural-language interpretation. Highlight any unusual findings or low-confidence
    predictions that warrant further investigation.

# ─── Output ─────────────────────────────────────────────────────────────────
output:
  base_dir: "outputs"
  checkpoint_dir: "outputs/checkpoints"
  predictions_dir: "outputs/predictions"
  metrics_dir: "outputs/metrics"
  report_dir: "outputs/report"
  report_filename: "report.html"
```

---

## 3. Interface & Type Signatures

All shapes use PyTorch conventions: `(B, ...)` = batch dimension. Type hints use `torch.Tensor`, `np.ndarray`, `Path` from `pathlib`.

### 3.1 `src/data/dataset.py`

```python
from pathlib import Path
from typing import Optional, Callable
import torch
from torch.utils.data import Dataset

class SpectraDataset(Dataset):
    """Lazy-loading HDF5 dataset with valid_mask support.
    
    Loads one HDF5 file at a time into memory on first access (per-file caching).
    Filters rows by group_id set membership for train/val/test partitioning.
    
    Args:
        file_paths: List of HDF5 file paths to include.
        group_ids: Set of group_ids to include (for split filtering).
        transform: Optional callable applied to spectrum tensor after loading.
        labeled_only: If True, skip rows with 0 components.
        usable_only: If True, skip rows where any component uses optical_depth_scale.
    """
    
    def __init__(
        self,
        file_paths: list[Path],
        group_ids: set[int],
        transform: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        labeled_only: bool = False,
        usable_only: bool = False,
    ) -> None: ...
    
    def __len__(self) -> int: ...
    
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | bool]:
        """Returns:
            {
                'spectrum':       Tensor[257],    # float32, invalid channels zeroed
                'valid_mask':     Tensor[257],    # bool
                'group_id':       int,
                'component_ids':  Tensor[K],      # int64, variable-length (K ≥ 0)
                'concentrations': Tensor[K],      # float32, ppm values (NaN for ODS entries)
                'has_labels':     bool,           # K > 0
                'is_usable':      bool,           # all components have ppm (no NaN in concentrations)
            }
        """
        ...

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict[str, torch.Tensor | list]:
        """Custom collate: pad variable-length component lists; stack fixed-size tensors.
        
        Returns:
            {
                'spectrum':       Tensor[B, 257],
                'valid_mask':     Tensor[B, 257],
                'group_id':       Tensor[B],           # int64
                'component_ids':  list[Tensor[Kᵢ]],    # variable length per sample
                'concentrations': list[Tensor[Kᵢ]],
                'has_labels':     Tensor[B],            # bool
                'is_usable':      Tensor[B],            # bool
            }
        """
        ...
```

### 3.2 `src/data/split.py`

```python
from pathlib import Path

def create_group_split(
    data_dir: Path,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, set[int]]:
    """Create deterministic group-aware train/val/test split.
    
    Args:
        data_dir: Path to directory containing HDF5 files.
        ratios: (train, val, test) fractions summing to 1.0.
        seed: Random seed for reproducibility.
    
    Returns:
        {'train': set[int], 'val': set[int], 'test': set[int]}
        
    Invariants:
        - Union of all sets == {0, 1, ..., 999_999}
        - All sets pairwise disjoint
        - |train| / total ≈ ratios[0], etc.
        - Deterministic: same seed → same split
    """
    ...

def sample_labeled_subset(
    group_ids: set[int],
    fraction: float,
    seed: int = 42,
) -> set[int]:
    """Sample a fraction of group_ids for the labeled training subset.
    
    Returns a subset of group_ids. All 3 rows per group are included.
    """
    ...
```

### 3.3 `src/data/preprocessing.py`

```python
from pathlib import Path
import torch
import numpy as np

class SpectralNormalizer:
    """Per-channel z-normalization fitted only on valid values from training set.
    
    Computes mean and std for each of the 257 channels using only valid entries
    (where valid_mask == 1). Channels with < min_valid samples use global stats.
    
    Attributes:
        mean: np.ndarray[257]  — per-channel mean
        std:  np.ndarray[257]  — per-channel std (floored at 1e-8)
    """
    
    def __init__(self, min_valid: int = 100) -> None: ...
    
    def fit(self, dataset: 'SpectraDataset') -> 'SpectralNormalizer':
        """Compute statistics from training dataset. Returns self for chaining."""
        ...
    
    def transform(self, spectrum: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Normalize spectrum. Invalid channels remain zero.
        Input:  spectrum (257,), valid_mask (257,)
        Output: normalized spectrum (257,)
        """
        ...
    
    def inverse_transform(self, spectrum: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Denormalize spectrum back to original scale."""
        ...
    
    def save(self, path: Path) -> None:
        """Save mean and std arrays as .npz file."""
        ...
    
    @classmethod
    def load(cls, path: Path) -> 'SpectralNormalizer':
        """Load from .npz file."""
        ...


def transmittance_to_absorbance(
    spectrum: torch.Tensor,
    valid_mask: torch.Tensor,
    clip_min: float = 1e-6,
) -> torch.Tensor:
    """Convert transmittance to absorbance: A = -log10(clip(T, clip_min, inf)).
    Invalid channels remain zero.
    Input/Output: (257,) or (B, 257)
    """
    ...
```

### 3.4 `src/data/distortions.py`

```python
import torch

def add_gaussian_noise(
    spectrum: torch.Tensor,      # (257,) or (B, 257)
    valid_mask: torch.Tensor,    # same shape
    snr: float,                  # signal-to-noise ratio
) -> torch.Tensor:
    """Add Gaussian noise to valid channels only. σ = mean(valid values) / SNR."""
    ...

def add_baseline_drift(
    spectrum: torch.Tensor,      # (257,) or (B, 257)
    wavenumbers: torch.Tensor,   # (257,)
    degree: int,                 # polynomial degree (1, 2, or 3)
    amplitude: float,            # coefficient magnitude
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Add polynomial baseline drift. Coefficients ~ U(-amplitude, amplitude)."""
    ...

def shift_wavenumber(
    spectrum: torch.Tensor,      # (257,)
    valid_mask: torch.Tensor,    # (257,)
    shift_channels: int,         # positive = shift right, negative = shift left
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift spectrum by N channels via cubic interpolation. Returns (shifted_spectrum, updated_valid_mask)."""
    ...

def drop_channels(
    valid_mask: torch.Tensor,    # (257,) or (B, 257)
    fraction: float,             # fraction of currently-valid channels to drop
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Randomly set a fraction of valid channels to invalid. Returns updated valid_mask."""
    ...
```

### 3.5 `src/models/encoder.py`

```python
import torch
import torch.nn as nn

class SpectralTransformerEncoder(nn.Module):
    """1D Transformer encoder for spectral data.
    
    Tokenizes the 257-channel spectrum into T = num_channels // patch_size tokens.
    Each token is linearly projected to embed_dim, added to learnable positional embeddings,
    and processed through L Transformer encoder layers with causal-free self-attention.
    Invalid tokens (from invalid channels) are masked in attention.
    
    Args:
        num_channels: Number of spectral channels (257).
        patch_size: Channels per token (1 = channel-level).
        embed_dim: Token embedding dimension.
        num_heads: Multi-head attention heads.
        num_layers: Number of Transformer encoder layers.
        ffn_dim: Feed-forward hidden dimension.
        dropout: Dropout rate.
        activation: Activation function ("gelu" or "relu").
    """
    
    def __init__(
        self,
        num_channels: int = 257,
        patch_size: int = 1,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None: ...
    
    @property
    def num_tokens(self) -> int:
        """Number of tokens: num_channels // patch_size."""
        ...
    
    @property
    def output_dim(self) -> int:
        """Output embedding dimension per token."""
        ...
    
    def forward(
        self,
        spectrum: torch.Tensor,      # (B, 257)
        valid_mask: torch.Tensor,     # (B, 257)
    ) -> torch.Tensor:
        """Encode spectrum into token embeddings.
        Input:  (B, 257), (B, 257)
        Output: (B, num_tokens, embed_dim)
        """
        ...
    
    def pool(
        self,
        token_embeddings: torch.Tensor,  # (B, T, D)
        valid_mask: torch.Tensor,         # (B, 257)
    ) -> torch.Tensor:
        """Mean-pool over valid tokens only.
        Output: (B, embed_dim)
        """
        ...
    
    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        ...
```

### 3.6 `src/models/mae.py`

```python
import torch
import torch.nn as nn

class MaskedSpectralAutoencoder(nn.Module):
    """Masked autoencoder for self-supervised spectral pretraining.
    
    Masks a fraction of valid tokens, encodes unmasked tokens, then uses a
    lightweight decoder to reconstruct the original values at masked positions.
    
    Args:
        encoder: SpectralTransformerEncoder instance.
        mask_ratio: Fraction of valid channels to mask (0.0–1.0).
        min_unmasked_fraction: Minimum fraction of valid channels to keep unmasked.
        decoder_layers: Number of Transformer decoder layers.
        decoder_dim: Decoder hidden dimension.
        decoder_heads: Decoder attention heads.
        aux_loss_weight: Weight for optional unmasked reconstruction regularization.
    """
    
    def __init__(
        self,
        encoder: 'SpectralTransformerEncoder',
        mask_ratio: float = 0.25,
        min_unmasked_fraction: float = 0.50,
        decoder_layers: int = 1,
        decoder_dim: int = 64,
        decoder_heads: int = 2,
        aux_loss_weight: float = 0.01,
    ) -> None: ...
    
    def forward(
        self,
        spectrum: torch.Tensor,      # (B, 257)
        valid_mask: torch.Tensor,     # (B, 257)
    ) -> dict[str, torch.Tensor]:
        """Forward pass with random masking.
        
        Returns:
            {
                'loss':       Tensor[],        # scalar, MSE on masked ∩ valid channels
                'pred':       Tensor[B, 257],  # reconstructed spectrum (all channels)
                'mask':       Tensor[B, 257],  # bool, True = channel was masked
                'cosine_sim': Tensor[],        # scalar, cosine similarity on masked positions
            }
        """
        ...
    
    def get_encoder(self) -> 'SpectralTransformerEncoder':
        """Extract the pretrained encoder (for downstream use)."""
        ...
```

### 3.7 `src/models/heads.py`

```python
import torch
import torch.nn as nn

class GasDetectionHead(nn.Module):
    """Multi-label gas presence classification head.
    
    Architecture: Linear → GELU → Dropout → Linear → logits
    
    Args:
        input_dim: Encoder output dimension (embed_dim).
        hidden_dim: Hidden layer width.
        num_classes: Number of gas classes.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 5336,
        dropout: float = 0.1,
    ) -> None: ...
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Input: (B, input_dim) → Output: (B, num_classes) raw logits."""
        ...


class ConcentrationRegressionHead(nn.Module):
    """Per-gas concentration regression head.
    
    Architecture: Linear → GELU → Dropout → Linear
    Predicts log10(ppm + 1) by default; caller handles inverse transform.
    
    Args:
        input_dim: Encoder output dimension.
        hidden_dim: Hidden layer width.
        num_classes: Number of gas classes.
        dropout: Dropout rate.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_classes: int = 5336,
        dropout: float = 0.1,
    ) -> None: ...
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Input: (B, input_dim) → Output: (B, num_classes) predicted transformed concentrations."""
        ...
```

### 3.8 `src/models/downstream.py`

```python
import torch
import torch.nn as nn

class DownstreamModel(nn.Module):
    """Frozen (or trainable) encoder + detection + regression heads.
    
    Args:
        encoder: SpectralTransformerEncoder (pretrained or random-init).
        detection_head: GasDetectionHead instance.
        regression_head: ConcentrationRegressionHead instance.
        freeze_encoder: If True, set encoder requires_grad=False.
    """
    
    def __init__(
        self,
        encoder: 'SpectralTransformerEncoder',
        detection_head: 'GasDetectionHead',
        regression_head: 'ConcentrationRegressionHead',
        freeze_encoder: bool = True,
    ) -> None: ...
    
    def forward(
        self,
        spectrum: torch.Tensor,      # (B, 257)
        valid_mask: torch.Tensor,     # (B, 257)
    ) -> dict[str, torch.Tensor]:
        """Returns:
            {
                'detection_logits':    Tensor[B, num_classes],
                'concentration_pred':  Tensor[B, num_classes],
                'features':            Tensor[B, embed_dim],    # pooled encoder output
            }
        """
        ...
```

### 3.9 `src/models/plsr.py`

```python
from pathlib import Path
import numpy as np

class PLSRBaseline:
    """PLSR wrapper for gas detection and concentration regression.
    
    Trains per-gas PLSR models for the top-K most frequent gases.
    Invalid channels are imputed with per-channel training mean before fitting.
    Detection is derived by thresholding regression output.
    
    Args:
        max_components: Maximum PLS components (selected via CV).
        cv_folds: Number of cross-validation folds.
        top_k_gases: Number of most-frequent gases to model.
    """
    
    def __init__(
        self,
        max_components: int = 50,
        cv_folds: int = 5,
        top_k_gases: int = 50,
    ) -> None: ...
    
    def fit(
        self,
        X: np.ndarray,                # (N, 257) spectra
        y_detect: np.ndarray,          # (N, K) binary presence labels
        y_conc: np.ndarray,            # (N, K) ppm concentrations
        valid_masks: np.ndarray,       # (N, 257) boolean masks
        gas_ids: list[int],            # K gas IDs being modeled
    ) -> 'PLSRBaseline': ...
    
    def predict(
        self,
        X: np.ndarray,                # (N, 257)
        valid_masks: np.ndarray,       # (N, 257)
    ) -> dict[str, np.ndarray]:
        """Returns:
            {
                'detection':     ndarray[N, K],  # binary predictions
                'concentration': ndarray[N, K],  # ppm predictions
                'gas_ids':       list[int],       # which K gases
            }
        """
        ...
    
    def save(self, path: Path) -> None: ...
    
    @classmethod
    def load(cls, path: Path) -> 'PLSRBaseline': ...
```

### 3.10 `src/training/pretrain.py`

```python
from pathlib import Path
import torch

def pretrain_mae(
    model: 'MaskedSpectralAutoencoder',
    train_dataset: 'SpectraDataset',
    val_dataset: 'SpectraDataset',
    config: dict,
    checkpoint_dir: Path,
    device: torch.device = torch.device('cuda'),
) -> dict[str, list[float]]:
    """Run MAE pretraining loop.
    
    Returns:
        {
            'train_loss':    list[float],  # per-epoch average training loss
            'val_loss':      list[float],  # per-epoch validation loss
            'val_cosine':    list[float],  # per-epoch validation cosine similarity
            'best_epoch':    int,
            'best_val_loss': float,
        }
    
    Side effects:
        - Saves checkpoints to checkpoint_dir/mae_epoch{N}.pt
        - Saves best checkpoint to checkpoint_dir/mae_best.pt
        - Saves training history to checkpoint_dir/pretrain_history.json
    """
    ...
```

### 3.11 `src/training/finetune.py`

```python
from pathlib import Path
import torch

def train_downstream(
    model: 'DownstreamModel',
    train_dataset: 'SpectraDataset',
    val_dataset: 'SpectraDataset',
    config: dict,
    checkpoint_dir: Path,
    variant: str = "sfm_frozen",        # "sfm_frozen" | "sfm_finetuned" | "from_scratch"
    device: torch.device = torch.device('cuda'),
) -> dict[str, list[float]]:
    """Train downstream heads (detection + regression).
    
    Returns training history with detection and regression losses and metrics.
    """
    ...
```

### 3.12 `src/training/evaluate.py`

```python
from pathlib import Path
from typing import Any

def evaluate_all(
    models: dict[str, Any],             # {'sfm_frozen': ..., 'sfm_finetuned': ..., 'scratch': ..., 'plsr': ...}
    test_dataset: 'SpectraDataset',
    wavenumbers: 'torch.Tensor',         # (257,)
    distortion_configs: list[dict],
    output_dir: Path,
    config: dict,
) -> dict[str, dict[str, float]]:
    """Evaluate all models on clean and distorted test data.
    
    Returns:
        {
            'sfm_frozen_clean':        {'detection_f1_micro': ..., 'detection_f1_macro': ..., ...},
            'sfm_frozen_noise_snr500': {...},
            'plsr_clean':              {...},
            ...
        }
    
    Side effects:
        - Saves predictions to output_dir/predictions/{model}_{condition}.npz
        - Saves metrics to output_dir/metrics/evaluation.json
    """
    ...
```

### 3.13 `src/visualization/report.py`

```python
from pathlib import Path

def generate_html_report(
    metrics: dict,                       # from evaluate_all()
    reconstruction_data: dict,           # {'originals': ..., 'predictions': ..., 'masks': ...}
    embedding_data: dict,                # {'coords_2d': ..., 'labels': ..., 'method': 'umap'|'tsne'}
    efficiency_data: dict,               # {fraction: {model: {metric: value}}}
    explanation_examples: list[dict],    # LLM-generated explanations
    config: dict,
    output_path: Path,
) -> None:
    """Generate self-contained interactive HTML report.
    
    Requirements:
        - Single .html file, no external dependencies
        - Plotly.js charts (CDN with inline fallback)
        - All sections from PROJECT_SPEC §9.2
        - Interactive: zoom, hover, pan, filter
    """
    ...
```

### 3.14 `src/llm/explainer.py`

```python
from typing import Optional

class SpectrumExplainer:
    """LLM-based natural language explanation of spectral predictions.
    
    Args:
        provider: LLM provider ("openai", "anthropic", "local").
        model: Model name (e.g., "gpt-4o").
        temperature: Sampling temperature.
        max_tokens: Maximum response length.
        system_prompt: System prompt for the LLM.
    """
    
    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o",
        temperature: float = 0.3,
        max_tokens: int = 500,
        system_prompt: Optional[str] = None,
    ) -> None: ...
    
    def explain(
        self,
        gas_names: list[str],
        concentrations: list[float],         # ppm
        confidence_scores: list[float],      # 0-1
        spectrum_summary: Optional[dict] = None,  # optional spectral features
    ) -> str:
        """Generate natural-language explanation for a single prediction.
        Returns: Explanation text (1-3 paragraphs).
        """
        ...
    
    def explain_batch(
        self,
        predictions: list[dict],
    ) -> list[str]:
        """Explain multiple predictions. Each dict has gas_names, concentrations, confidence_scores."""
        ...
```

---

## 4. Milestone Breakdown

### M0: Environment & Group-Aware HDF5 Loader

**Day 1 | Files:** `requirements.txt`, `.gitignore`, `configs/default.yaml`, `src/data/dataset.py`, `src/data/split.py`, `tests/test_dataset.py`, `tests/test_split.py`

**Deliverables:**
1. Python environment with all dependencies installable via `pip install -r requirements.txt`
2. `SpectraDataset` class that loads HDF5 files and returns sample dicts
3. `create_group_split` function producing deterministic 80/10/10 split
4. `sample_labeled_subset` for downstream data budget
5. Custom `collate_fn` handling variable-length component lists
6. Proper handling of invalid channels (zeroed placeholder values)
7. Correct identification of ppm-usable vs ODS-contaminated rows
8. Group-level filtering ensuring all 3 rows of a group stay together

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M0-T1` | `test_dataset_loads_single_file` | `SpectraDataset` loads `spectra_0000.h5`; `len(dataset) > 0`; `__getitem__(0)` returns dict with keys `{spectrum, valid_mask, group_id, component_ids, concentrations, has_labels, is_usable}` |
| `M0-T2` | `test_spectrum_shape_and_dtype` | `sample['spectrum'].shape == (257,)` and `dtype == float32` |
| `M0-T3` | `test_invalid_channels_zeroed` | For any sample: `spectrum[~valid_mask].abs().sum() == 0` (invalid channels are exactly 0, not 1.0) |
| `M0-T4` | `test_valid_mask_boolean` | `valid_mask.dtype == torch.bool`; values are only True/False |
| `M0-T5` | `test_group_split_disjoint` | `train ∩ val == ∅`, `train ∩ test == ∅`, `val ∩ test == ∅` |
| `M0-T6` | `test_group_split_exhaustive` | `train ∪ val ∪ test == {0, ..., 999_999}` |
| `M0-T7` | `test_group_split_deterministic` | Two calls with same seed produce identical splits |
| `M0-T8` | `test_group_split_ratio` | `|train| / 1M ∈ [0.799, 0.801]`, `|val| / 1M ∈ [0.099, 0.101]` |
| `M0-T9` | `test_all_group_rows_same_split` | For 100 random groups, all 3 rows have same split membership |
| `M0-T10` | `test_usable_only_filter` | With `usable_only=True`, every returned sample has `is_usable == True` |
| `M0-T11` | `test_collate_fn` | Batch of 4 samples collates correctly; `spectrum` shape `(4, 257)` |
| `M0-T12` | `test_labeled_subset_size` | `sample_labeled_subset(train_groups, 0.1)` returns ~80,000 groups (±1%) |
| `M0-T13` | `test_ods_handling` | Samples with ODS entries have `is_usable == False`; concentrations contain NaN for ODS entries |
| `M0-T14` | `test_label_decoding` | Component IDs and concentrations correctly decoded from variable-length arrays using offsets |

---

### M1: Normalizer & 1D MAE Backbone

**Day 2 | Files:** `src/data/preprocessing.py`, `src/models/encoder.py`, `src/models/mae.py`, `tests/test_preprocessing.py`, `tests/test_encoder.py`, `tests/test_mae.py`

**Deliverables:**
1. `SpectralNormalizer` with fit/transform/save/load
2. `transmittance_to_absorbance` conversion function
3. `SpectralTransformerEncoder` with attention masking for invalid tokens
4. `MaskedSpectralAutoencoder` with valid-aware masking and reconstruction loss

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M1-T1` | `test_normalizer_fit_ignores_invalid` | After fit, transform a sample: valid channels have mean ≈ 0 (±0.5); invalid channels remain 0 |
| `M1-T2` | `test_normalizer_roundtrip` | `inverse_transform(transform(x)) ≈ x` within 1e-5 for valid channels |
| `M1-T3` | `test_normalizer_save_load` | Save → load → transform produces identical output |
| `M1-T4` | `test_absorbance_conversion` | T=0.5 → A ≈ 0.301; T=1.0 → A ≈ 0; invalid channels remain 0 |
| `M1-T5` | `test_encoder_output_shape` | `(B=4, 257), (B=4, 257) → (B=4, 257, 128)` with default config |
| `M1-T6` | `test_encoder_param_count` | `count_parameters() < 5_000_000` |
| `M1-T7` | `test_encoder_pool_ignores_invalid` | Pooled output shape `(B, 128)`; all-invalid rows produce zero vector |
| `M1-T8` | `test_mae_output_keys` | Forward returns dict with keys `{loss, pred, mask, cosine_sim}` |
| `M1-T9` | `test_mae_mask_only_valid` | `mask` is True only where `valid_mask` is True |
| `M1-T10` | `test_mae_mask_ratio` | Fraction of masked valid channels ≈ `mask_ratio` (±5%) |
| `M1-T11` | `test_mae_min_unmasked` | At least 50% of valid channels remain unmasked per sample |
| `M1-T12` | `test_mae_loss_on_masked_valid_only` | Loss gradient flows only through masked valid positions (verify with hook) |
| `M1-T13` | `test_mae_pred_shape` | `pred.shape == (B, 257)` |

---

### M2: Self-Supervised Pretraining Pipeline

**Day 3 | Files:** `src/training/pretrain.py`, `scripts/run_pretrain.py`

**Deliverables:**
1. Complete pretraining loop with AdamW, cosine schedule, warmup, mixed precision
2. Checkpointing and history logging
3. Smoke test: 2 epochs on 1 HDF5 file converges

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M2-T1` | `test_pretrain_smoke_2_epochs` | Runs 2 epochs on first HDF5 file without error; returns history dict |
| `M2-T2` | `test_loss_decreases` | `history['train_loss'][1] < history['train_loss'][0]` |
| `M2-T3` | `test_checkpoint_saved` | `mae_best.pt` exists in checkpoint dir; is loadable via `torch.load` |
| `M2-T4` | `test_checkpoint_contains_keys` | Checkpoint has keys: `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `val_loss`, `config` |
| `M2-T5` | `test_resume_from_checkpoint` | Resume from epoch 1 checkpoint; runs epoch 2 without error; loss is consistent |
| `M2-T6` | `test_history_json_saved` | `pretrain_history.json` exists and is valid JSON |

---

### M3: Downstream Labeled Heads & From-Scratch Baseline

**Day 4 | Files:** `src/models/heads.py`, `src/models/downstream.py`, `src/training/finetune.py`, `scripts/run_downstream.py`, `tests/test_heads.py`

**Deliverables:**
1. Detection and regression heads with correct I/O shapes
2. `DownstreamModel` combining frozen encoder + heads
3. Training loop for downstream heads
4. From-scratch baseline using same code path

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M3-T1` | `test_detection_head_shape` | `(B=4, 128) → (B=4, 5336)` |
| `M3-T2` | `test_regression_head_shape` | `(B=4, 128) → (B=4, 5336)` |
| `M3-T3` | `test_downstream_frozen_encoder` | With `freeze_encoder=True`: all encoder params have `requires_grad == False` |
| `M3-T4` | `test_downstream_unfrozen_encoder` | With `freeze_encoder=False`: encoder params have `requires_grad == True` |
| `M3-T5` | `test_downstream_forward_shape` | Returns dict with `detection_logits (B, C)`, `concentration_pred (B, C)`, `features (B, D)` |
| `M3-T6` | `test_finetune_smoke_2_epochs` | Runs 2 epochs on small labeled subset without error |
| `M3-T7` | `test_both_losses_decrease` | Detection and regression losses both decrease over 2 epochs |
| `M3-T8` | `test_from_scratch_same_code_path` | From-scratch variant trains without error using `freeze_encoder=False` and random-init encoder |
| `M3-T9` | `test_regression_masked_loss` | Loss for absent gases is exactly 0 (verified via manual label construction) |

---

### M4: PLSR Baseline & Distortion Evaluation Suite

**Day 5 | Files:** `src/models/plsr.py`, `src/training/evaluate.py`, `src/data/distortions.py`, `scripts/run_plsr.py`, `scripts/run_evaluate.py`, `tests/test_plsr.py`, `tests/test_distortions.py`

**Deliverables:**
1. PLSR baseline training and prediction
2. All 4 distortion functions
3. Unified evaluation engine computing all metrics for all models × all conditions

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M4-T1` | `test_plsr_fit_predict_shapes` | Fit on 100 samples; predict returns `detection (100, K)` and `concentration (100, K)` |
| `M4-T2` | `test_plsr_save_load` | Save → load → predict produces identical output |
| `M4-T3` | `test_gaussian_noise_shape` | Output shape matches input; noise only on valid channels |
| `M4-T4` | `test_gaussian_noise_magnitude` | With SNR=1000: `std(noisy - clean) ≈ mean(clean) / 1000` (±20%) |
| `M4-T5` | `test_baseline_drift_shape` | Output shape matches input |
| `M4-T6` | `test_wavenumber_shift_valid_mask` | Shift ±1 channel: output valid_mask has ≤ original valid count |
| `M4-T7` | `test_channel_dropout_fraction` | 10% dropout: `sum(new_mask) ≈ 0.9 × sum(old_mask)` (±5%) |
| `M4-T8` | `test_evaluate_all_returns_metrics` | `evaluate_all` returns dict with expected keys; all metric values are finite |
| `M4-T9` | `test_metrics_json_saved` | `evaluation.json` saved and valid JSON; contains entries for all model×condition combos |

---

### M5: Latent Visualization & Interactive HTML Report

**Day 6 | Files:** `src/visualization/embeddings.py`, `src/visualization/reconstruction.py`, `src/visualization/report.py`, `scripts/generate_report.py`

**Deliverables:**
1. t-SNE/UMAP embedding computation
2. Reconstruction overlay plot generation
3. Self-contained interactive HTML report

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M5-T1` | `test_umap_output_shape` | UMAP on 500 samples → `(500, 2)` coordinates |
| `M5-T2` | `test_tsne_output_shape` | t-SNE on 500 samples → `(500, 2)` coordinates |
| `M5-T3` | `test_html_report_generated` | `report.html` exists; file size > 10KB |
| `M5-T4` | `test_html_self_contained` | Report contains no `<link rel="stylesheet" href=` or `<script src=` pointing to local files (CDN OK) |
| `M5-T5` | `test_html_contains_plotly` | Report contains `Plotly.newPlot` or `plotly` string |
| `M5-T6` | `test_html_all_sections` | Report HTML contains markers/headings for all 9 sections from spec |

---

### M6: LLM Explainer Layer & End-to-End Smoke Test

**Day 7 | Files:** `src/llm/explainer.py`, final `README.md`, conceptual research writeup

**Deliverables:**
1. LLM explainer producing coherent natural-language explanations
2. End-to-end pipeline smoke test (pretrain → downstream → evaluate → report)
3. Complete README with reproducibility instructions
4. Conceptual research report (Step 1 of task)

**Unit Test Acceptance Criteria:**

| Test ID | Test | Pass Condition |
|---------|------|----------------|
| `M6-T1` | `test_explainer_returns_string` | `explain(["CO2", "H2O"], [100, 500], [0.95, 0.87])` returns non-empty string |
| `M6-T2` | `test_explainer_batch` | `explain_batch([...])` returns list of strings matching input length |
| `M6-T3` | `test_end_to_end_pipeline` | Full pipeline runs on 1 HDF5 file (2 pretrain epochs, 2 downstream epochs, PLSR on 100 samples, evaluation, report generation) without error |
| `M6-T4` | `test_reproducibility` | Two runs with same seed produce identical split, identical model init, and metrics within 1e-6 |
| `M6-T5` | `test_gitignore_covers_outputs` | `.gitignore` includes `outputs/`, `__pycache__/`, `*.pt`, `*.pkl`, `Internship_Spectra_3M/data/` |
| `M6-T6` | `test_readme_has_instructions` | `README.md` contains sections: Installation, Data Setup, Training, Evaluation, Report |

---

## 5. Dependency Graph

```
M0 (data loader, split) ─────┬──→ M1 (normalizer, encoder, MAE) ──→ M2 (pretrain loop) ──→ M3 (downstream) ──┐
                              │                                                                                │
                              └──→ M4 (PLSR, distortions, eval engine) ────────────────────────────────────────┤
                                                                                                               │
                                                                                              M5 (viz, report) ←┘
                                                                                                    │
                                                                                              M6 (LLM, polish)
```

**Key dependencies:**
- **M0 → everything:** All modules depend on the data loading interface.
- **M1 → M2:** Pretraining needs the MAE model.
- **M2 → M3:** Downstream training needs pretrained encoder weights.
- **M0 → M4:** PLSR and distortions depend only on data loading (independent of neural models).
- **M3 + M4 → M5:** Report needs metrics from all models.
- **M5 → M6:** Integration and polish depend on everything else.

**Parallelizable after M0:** M1 and M4 can proceed simultaneously (no shared files).
**Parallelizable after M2:** M3 (downstream) and remaining M4 work (evaluation engine) can proceed simultaneously.

---

## 6. Subagent Parallelization Plan

### Phase 1: Foundation (Sequential)
**Agent LEAD** handles M0 alone — it defines the interfaces all other modules depend on.

### Phase 2: Model + Baselines (Parallel after M0)

| Agent | Assigned Files | Reads (no write) | Dependencies |
|-------|---------------|-------------------|--------------|
| **Agent A (Neural Models)** | `src/models/encoder.py`, `src/models/mae.py`, `src/models/heads.py`, `src/models/downstream.py`, `tests/test_encoder.py`, `tests/test_mae.py`, `tests/test_heads.py` | `src/data/dataset.py` (interface only) | M0 complete |
| **Agent B (Data Processing)** | `src/data/preprocessing.py`, `src/data/distortions.py`, `tests/test_preprocessing.py`, `tests/test_distortions.py` | `src/data/dataset.py` (interface only) | M0 complete |
| **Agent C (PLSR)** | `src/models/plsr.py`, `tests/test_plsr.py` | `src/data/dataset.py` (interface only) | M0 complete |

**Zero file overlap guarantee:** Agents A, B, C write to completely disjoint file sets.

### Phase 3: Training Loops (Sequential per neural, parallel with PLSR)

| Agent | Assigned Files | Dependencies |
|-------|---------------|--------------|
| **Agent D (Pretrain Loop)** | `src/training/pretrain.py`, `scripts/run_pretrain.py` | M1 (Agent A) complete |
| **Agent E (PLSR Training)** | `scripts/run_plsr.py` | M0 + Agent C complete |

### Phase 4: Downstream + Evaluation (After pretraining)

| Agent | Assigned Files | Dependencies |
|-------|---------------|--------------|
| **Agent F (Downstream)** | `src/training/finetune.py`, `scripts/run_downstream.py` | M2 (Agent D) complete |
| **Agent G (Evaluation)** | `src/training/evaluate.py`, `scripts/run_evaluate.py` | Agent F + Agent E complete |

### Phase 5: Visualization + Polish (After evaluation)

| Agent | Assigned Files | Dependencies |
|-------|---------------|--------------|
| **Agent H (Visualization)** | `src/visualization/embeddings.py`, `src/visualization/reconstruction.py`, `src/visualization/report.py`, `scripts/generate_report.py` | Agent G complete |
| **Agent I (LLM)** | `src/llm/explainer.py` | Can start after M0; independent of neural training |

**Agent I** (LLM explainer) has no dependencies on neural training and can be developed in parallel with any phase.

---

## 7. Artifact Formats

### Checkpoint (`.pt`)

```python
{
    'epoch': int,
    'model_state_dict': OrderedDict,
    'optimizer_state_dict': OrderedDict,
    'scheduler_state_dict': OrderedDict,
    'val_loss': float,
    'config': dict,                      # snapshot of config at training time
    'global_step': int,
}
```

### Training History (`.json`)

```json
{
    "train_loss": [0.05, 0.03, ...],
    "val_loss": [0.06, 0.04, ...],
    "val_cosine": [0.85, 0.90, ...],
    "best_epoch": 42,
    "best_val_loss": 0.012,
    "wall_time_seconds": 3600,
    "config": {}
}
```

### Evaluation Metrics (`evaluation.json`)

```json
{
    "sfm_frozen_clean": {
        "detection_f1_micro": 0.82,
        "detection_f1_macro": 0.65,
        "detection_precision_micro": 0.80,
        "detection_recall_micro": 0.84,
        "regression_mae_mean": 150.2,
        "regression_r2_mean": 0.75,
        "regression_mape_mean": 25.3,
        "per_gas": {
            "CO2": {"f1": 0.95, "mae": 10.5, "r2": 0.98, "support": 1234},
            "H2O": {"f1": 0.92, "mae": 25.1, "r2": 0.95, "support": 987}
        }
    },
    "sfm_frozen_noise_snr500": { "...": "..." },
    "scratch_clean": { "...": "..." },
    "plsr_clean": { "...": "..." }
}
```

### Predictions (`.npz`)

```python
{
    'detection_pred': ndarray[N, C],      # binary predictions
    'detection_prob': ndarray[N, C],      # sigmoid probabilities
    'concentration_pred': ndarray[N, C],  # ppm predictions
    'detection_true': ndarray[N, C],      # ground truth binary
    'concentration_true': ndarray[N, C],  # ground truth ppm
    'group_ids': ndarray[N],
}
```

---

## 8. Dependencies (`requirements.txt`)

```
# Core
torch>=2.0.0
numpy>=1.24.0
h5py>=3.8.0
scikit-learn>=1.3.0
pyyaml>=6.0

# Visualization
plotly>=5.15.0
umap-learn>=0.5.3
matplotlib>=3.7.0

# LLM
openai>=1.0.0
# anthropic>=0.18.0  # uncomment if using Claude

# Utilities
tqdm>=4.65.0
pandas>=2.0.0

# Testing
pytest>=7.0.0
```

---

## 9. Priority & Critical Path

**Critical path:** M0 → M1 → M2 → M3 → M5 → M6

**Time-boxed schedule:**

| Day | Milestone | Critical Path? | Parallelizable With |
|-----|-----------|----------------|---------------------|
| 1 | M0 | ✅ | — |
| 2 | M1 | ✅ | M4 partial (distortions) |
| 3 | M2 | ✅ | M4 (PLSR fitting) |
| 4 | M3 | ✅ | M4 (evaluation engine) |
| 5 | M4 completion | ⬜ | M5 partial (viz framework) |
| 6 | M5 | ✅ | LLM explainer |
| 7 | M6 | ✅ | — |

**If behind schedule:** Drop data efficiency curves (expensive), reduce seeds from 3→1, reduce UMAP samples, skip SFM-finetuned variant.
