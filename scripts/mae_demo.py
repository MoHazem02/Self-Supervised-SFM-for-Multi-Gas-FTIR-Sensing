#!/usr/bin/env python3
"""
Simple MAE demonstration script that generates plots and saves them to outputs/m1/
"""

import sys
import os
sys.path.insert(0, '.')

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import h5py

from src.models.encoder import SpectralTransformerEncoder
from src.models.mae import MaskedSpectralAutoencoder
from src.data.dataset import SpectraDataset
from src.data.split import create_group_split

def main():
    """Run MAE demonstration and generate plots."""
    
    print("Running MAE demonstration...")
    
    # Create output directory
    output_dir = Path("outputs/m1")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load wavenumbers for x-axis
    with h5py.File('Internship_Spectra_3M/data/spectra_0000.h5', 'r') as f:
        wavenumbers = f['wavenumbers'][:]
    
    # Load a sample spectrum
    file_paths = [Path("Internship_Spectra_3M/data/spectra_0000.h5")]
    splits = create_group_split(Path("Internship_Spectra_3M/data"), seed=42)
    train_groups = splits['train']
    dataset = SpectraDataset(file_paths, train_groups)
    
    # Get first sample
    sample = dataset[0]
    spectrum = sample['spectrum'].numpy()
    valid_mask = sample['valid_mask'].numpy()
    
    print(f"Spectrum shape: {spectrum.shape}")
    print(f"Valid channels: {valid_mask.sum()}/{len(valid_mask)} ({100*valid_mask.sum()/len(valid_mask):.1f}%)")
    
    # Create encoder and MAE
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
    
    print(f"Encoder parameter count: {encoder.count_parameters():,}")
    print(f"Total MAE parameter count: {mae.count_parameters():,}")
    
    # Convert to tensors
    spectrum_tensor = torch.from_numpy(spectrum).float()
    valid_mask_tensor = torch.from_numpy(valid_mask).bool()
    
    # Forward pass
    with torch.no_grad():
        output = mae(spectrum_tensor, valid_mask_tensor)
    
    print("\nMAE output:")
    print(f"  Loss: {output['loss'].item():.6f}")
    print(f"  Cosine similarity: {output['cosine_sim'].item():.6f}")
    print(f"  Prediction shape: {output['pred'].shape}")
    print(f"  Mask shape: {output['mask'].shape}")
    
    # Extract results
    pred_spectrum = output['pred'].squeeze().numpy()  # Remove batch dimension
    mask = output['mask'].squeeze().numpy()  # Remove batch dimension
    
    # Identify different types of positions
    masked_positions = mask & valid_mask  # Masked and valid
    unmasked_positions = ~mask & valid_mask  # Unmasked and valid
    invalid_positions = ~valid_mask  # Invalid positions
    
    # Plot original vs reconstructed
    plt.figure(figsize=(15, 8))
    
    # Plot valid unmasked channels
    plt.plot(wavenumbers[unmasked_positions], spectrum[unmasked_positions], 
             'bo', markersize=2, label='Unmasked (input)', alpha=0.7)
    
    # Plot valid masked channels (input)
    plt.plot(wavenumbers[masked_positions], spectrum[masked_positions], 
             'ro', markersize=2, label='Masked (target)', alpha=0.7)
    
    # Plot reconstructed values at masked positions
    plt.plot(wavenumbers[masked_positions], pred_spectrum[masked_positions], 
             'go', markersize=2, label='Reconstructed', alpha=0.7)
    
    # Plot full reconstructed spectrum for context
    plt.plot(wavenumbers[valid_mask], pred_spectrum[valid_mask], 
             'g-', linewidth=1, alpha=0.3, label='Full reconstruction (context)')
    
    # Show invalid positions
    plt.plot(wavenumbers[invalid_positions], spectrum[invalid_positions], 
             'kx', markersize=1, label='Invalid positions', alpha=0.5)
    
    plt.xlabel('Wavenumber (cm⁻¹)')
    plt.ylabel('Transmittance')
    plt.title('MAE Reconstruction Demo')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "reconstruction_demo.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot reconstruction error on masked positions
    plt.figure(figsize=(15, 6))
    error = pred_spectrum[masked_positions] - spectrum[masked_positions]
    plt.scatter(wavenumbers[masked_positions], error, alpha=0.7)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.xlabel('Wavenumber (cm⁻¹)')
    plt.ylabel('Reconstruction Error')
    plt.title('Reconstruction Error on Masked Positions')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "reconstruction_error.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nMean absolute error on masked positions: {np.abs(error).mean():.6f}")
    print(f"Root mean square error on masked positions: {np.sqrt((error**2).mean()):.6f}")
    
    # Simple optimization demo
    # Reset model for training demo
    encoder = SpectralTransformerEncoder(
        num_channels=257,
        patch_size=1,
        embed_dim=32,
        num_heads=2,
        num_layers=1,
        ffn_dim=64
    )
    
    mae = MaskedSpectralAutoencoder(
        encoder=encoder,
        mask_ratio=0.3,
        decoder_dim=16,
        decoder_layers=1
    )
    
    # Simple training loop
    optimizer = torch.optim.Adam(mae.parameters(), lr=0.001)
    losses = []
    
    # Train for a few steps
    print("\nRunning simple optimization...")
    for step in range(20):
        optimizer.zero_grad()
        output = mae(spectrum_tensor, valid_mask_tensor)
        loss = output['loss']
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        
        if step % 5 == 0:
            print(f"Step {step:2d}: Loss = {loss.item():.6f}")
    
    # Plot loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(losses, 'b-o', markersize=4)
    plt.xlabel('Optimization Step')
    plt.ylabel('Loss')
    plt.title('MAE Loss During Simple Optimization')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "optimization_loss.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nInitial loss: {losses[0]:.6f}")
    print(f"Final loss: {losses[-1]:.6f}")
    print(f"Improvement: {losses[0] - losses[-1]:.6f}")
    
    print(f"\nDemo completed! Outputs saved to {output_dir}")
    return True

if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] MAE demonstration completed!")
    else:
        print("\n[ERROR] MAE demonstration failed.")