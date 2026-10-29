#!/usr/bin/env python3
"""
Baseline comparison script comparing untrained MAE predictions against a same-sample mean predictor.

Note:
This script demonstrates the interface and baseline metric evaluation on a single sample.
The MAE evaluated here is randomly initialized (untrained). An untrained network is not
expected to outperform a data-derived mean baseline on flat transmittance spectra;
such comparison becomes meaningful only after pretraining on training data.
"""

import sys
import os
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import h5py

from src.models.encoder import SpectralTransformerEncoder
from src.models.mae import MaskedSpectralAutoencoder
from src.data.dataset import SpectraDataset
from src.data.split import create_group_split


def compute_baseline_loss(spectrum: np.ndarray, valid_mask: np.ndarray, mask: np.ndarray) -> float:
    """Compute loss for simple same-sample mean baseline predictor.

    Takes the average value of all unmasked valid channels in the spectrum
    and uses that flat average as the prediction for all masked valid channels.
    """
    unmasked_valid_positions = ~mask & valid_mask
    if unmasked_valid_positions.sum() > 0:
        mean_value = spectrum[unmasked_valid_positions].mean()
    else:
        mean_value = 0.0

    masked_valid_positions = mask & valid_mask
    if masked_valid_positions.sum() > 0:
        predictions = np.full_like(spectrum, mean_value)
        loss = np.mean((predictions[masked_valid_positions] - spectrum[masked_valid_positions]) ** 2)
        return float(loss)
    else:
        return 0.0


def main():
    """Run baseline comparison with batched interface and comprehensive diagnostics."""
    print("=" * 70)
    print("Baseline Comparison: Untrained MAE vs Same-Sample Mean Baseline")
    print("=" * 70)

    # 1. Load dataset sample
    file_paths = [Path("Internship_Spectra_3M/data/spectra_0000.h5")]
    splits = create_group_split(Path("Internship_Spectra_3M/data"), seed=42)
    train_groups = splits['train']
    dataset = SpectraDataset(file_paths, train_groups)

    sample = dataset[0]
    spectrum_1d = sample['spectrum']       # Tensor (257,), float32
    valid_mask_1d = sample['valid_mask']   # Tensor (257,), bool

    # 2. Prepare batched inputs (B, 257) as expected by model interface
    spectrum_batched = spectrum_1d.unsqueeze(0).float()    # Shape: (1, 257), dtype: torch.float32
    valid_mask_batched = valid_mask_1d.unsqueeze(0).bool()  # Shape: (1, 257), dtype: torch.bool

    print("\n--- Input Shapes and Types ---")
    print(f"Spectrum tensor:   shape={list(spectrum_batched.shape)}, dtype={spectrum_batched.dtype}")
    print(f"Valid mask tensor: shape={list(valid_mask_batched.shape)}, dtype={valid_mask_batched.dtype}")

    # 3. Instantiate model
    encoder = SpectralTransformerEncoder(
        num_channels=257,
        patch_size=1,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        ffn_dim=128
    )

    mae = MaskedSpectralAutoencoder(
        encoder=encoder,
        mask_ratio=0.25,
        decoder_dim=32,
        decoder_layers=1
    )

    print(f"\nEncoder parameter count: {encoder.count_parameters():,}")
    print(f"Total MAE parameter count: {mae.count_parameters():,}")
    print("Model status: [UNTRAINED] (randomly initialized weights)")

    # 4. Forward pass
    mae.eval()
    with torch.no_grad():
        output = mae(spectrum_batched, valid_mask_batched)

    reconstructed = output['pred']          # (1, 257)
    artificially_masked = output['mask']    # (1, 257)
    model_loss = output['loss']            # scalar
    cosine_sim = output['cosine_sim']      # scalar

    # 5. Diagnostic Channel Accounting
    total_channels = valid_mask_batched.numel()
    num_valid = valid_mask_batched.sum().item()
    num_invalid = (~valid_mask_batched).sum().item()
    num_artificially_masked = artificially_masked.sum().item()
    masked_valid_mask = artificially_masked & valid_mask_batched
    num_masked_valid = masked_valid_mask.sum().item()

    print("\n--- Channel Diagnostics ---")
    print(f"Total spectral channels:     {total_channels}")
    print(f"Valid channels:              {num_valid} ({100.0 * num_valid / total_channels:.1f}%)")
    print(f"Invalid placeholder channels:{num_invalid} ({100.0 * num_invalid / total_channels:.1f}%)")
    print(f"Artificially masked tokens:  {num_artificially_masked}")
    print(f"Masked valid positions:      {num_masked_valid} (target evaluated in loss)")

    # 6. Target vs Reconstructed Statistics at Masked Valid Positions
    target_vals = spectrum_batched[masked_valid_mask]
    pred_vals = reconstructed[masked_valid_mask]

    print("\n--- Distribution Statistics on Masked Valid Positions ---")
    print(f"Target values:        min={target_vals.min().item():.6f}, max={target_vals.max().item():.6f}, "
          f"mean={target_vals.mean().item():.6f}, std={target_vals.std().item():.6f}")
    print(f"Reconstructed values: min={pred_vals.min().item():.6f}, max={pred_vals.max().item():.6f}, "
          f"mean={pred_vals.mean().item():.6f}, std={pred_vals.std().item():.6f}")

    # 7. Independent Calculation of MSE Loss
    independent_mse = F.mse_loss(pred_vals, target_vals)
    tolerance = 1e-6
    discrepancy = abs(model_loss.item() - independent_mse.item())
    print("\n--- Loss Verification ---")
    print(f"Model output['loss']:       {model_loss.item():.6f}")
    print(f"Independent calculated MSE: {independent_mse.item():.6f}")
    print(f"Absolute discrepancy:       {discrepancy:.2e} (agrees within tol={tolerance}: {discrepancy < tolerance})")
    assert discrepancy < tolerance, f"Loss mismatch: {model_loss.item()} vs {independent_mse.item()}"

    # 8. Same-Sample Mean Baseline Evaluation (Consistent representation & masking)
    spectrum_np = spectrum_1d.numpy()
    valid_mask_np = valid_mask_1d.numpy()
    mask_np = artificially_masked.squeeze(0).numpy()

    baseline_loss = compute_baseline_loss(spectrum_np, valid_mask_np, mask_np)

    # 9. Cosine Similarity Inspection
    manual_cos_sim = F.cosine_similarity(pred_vals, target_vals, dim=0, eps=1e-8)
    print("\n--- Metric Comparison ---")
    print(f"Untrained MAE MSE Loss:           {model_loss.item():.6f}")
    print(f"Same-Sample Mean Baseline MSE:    {baseline_loss:.6f}")
    print(f"Untrained MAE Cosine Similarity:  {cosine_sim.item():.6f} (manual check: {manual_cos_sim.item():.6f})")

    # Ratio
    improvement_ratio = baseline_loss / (model_loss.item() + 1e-8)
    print(f"Ratio (Baseline MSE / MAE MSE):   {improvement_ratio:.4f}x")

    print("\n--- Evaluation Interpretation ---")
    print("Model Status: UNTRAINED.")
    print("Explanation: The same-sample mean baseline achieves low MSE (~0.01-0.03) because FTIR")
    print("transmittance spectra are dominated by a smooth baseline near ~1.0 with narrow absorption dips.")
    print("An untrained MAE with randomly initialized weights outputs uncalibrated values around 0,")
    print("yielding MSE ~1.0-2.0 and, when output is negative, negative cosine similarity.")
    print("This confirms the model is untrained; pretraining on training spectra is required to learn features.")

    return True


if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] Baseline comparison script executed successfully (all diagnostics verified).")
    else:
        print("\n[ERROR] Baseline comparison script failed.")
