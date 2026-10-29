"""Spectral preprocessing utilities for transmittance and absorbance transformations."""
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


class SpectralNormalizer:
    """Per-channel z-normalization fitted only on valid values from training set.
    
    Computes mean and std for each of the 257 channels using only valid entries
    (where valid_mask == 1). Channels with < min_valid samples use global stats.
    
    Attributes:
        mean: np.ndarray[257]  — per-channel mean
        std:  np.ndarray[257]  — per-channel std (floored at 1e-8)
    """
    
    def __init__(self, min_valid: int = 100) -> None:
        self.min_valid = min_valid
        self.mean = None
        self.std = None
        self.fitted = False
    
    def fit(self, dataset) -> 'SpectralNormalizer':
        """Compute statistics from training dataset. Returns self for chaining.
        
        Args:
            dataset: SpectraDataset instance with training data
        """
        # Initialize accumulators
        sum_values = np.zeros(257, dtype=np.float64)
        sum_squares = np.zeros(257, dtype=np.float64)
        counts = np.zeros(257, dtype=np.int64)
        
        # Iterate through dataset to compute per-channel statistics
        for i in range(len(dataset)):
            sample = dataset[i]
            spectrum = sample['spectrum'].numpy()  # (257,)
            valid_mask = sample['valid_mask'].numpy()  # (257,)
            
            # Accumulate only valid values
            for ch in range(257):
                if valid_mask[ch]:
                    sum_values[ch] += spectrum[ch]
                    sum_squares[ch] += spectrum[ch] * spectrum[ch]
                    counts[ch] += 1
        
        # Compute mean and std
        self.mean = np.zeros(257, dtype=np.float32)
        self.std = np.ones(257, dtype=np.float32)  # Default to 1.0 for channels with insufficient data
        
        for ch in range(257):
            if counts[ch] >= self.min_valid:
                mean_val = sum_values[ch] / counts[ch]
                variance = (sum_squares[ch] / counts[ch]) - (mean_val * mean_val)
                std_val = np.sqrt(max(variance, 1e-10))  # Floor at 1e-10 to avoid numerical issues
                
                self.mean[ch] = mean_val
                self.std[ch] = max(std_val, 1e-8)  # Floor at 1e-8
            else:
                # Use global statistics for channels with insufficient data
                if ch == 0:
                    # Compute global mean and std across all channels with sufficient data
                    valid_means = []
                    valid_stds = []
                    for c in range(257):
                        if counts[c] >= self.min_valid:
                            mean_val = sum_values[c] / counts[c]
                            variance = (sum_squares[c] / counts[c]) - (mean_val * mean_val)
                            std_val = np.sqrt(max(variance, 1e-10))
                            valid_means.append(mean_val)
                            valid_stds.append(std_val)
                    
                    if valid_means:
                        global_mean = np.mean(valid_means)
                        global_std = np.mean(valid_stds)
                        self.mean[ch] = global_mean
                        self.std[ch] = global_std
                    else:
                        self.mean[ch] = 0.0
                        self.std[ch] = 1.0
        
        # Fill remaining channels with global stats if needed
        valid_channels = counts >= self.min_valid
        if not np.all(valid_channels):
            # Use mean of valid channel stats for invalid channels
            if np.any(valid_channels):
                valid_mean = np.mean(self.mean[valid_channels])
                valid_std = np.mean(self.std[valid_channels])
                self.mean[~valid_channels] = valid_mean
                self.std[~valid_channels] = valid_std
            else:
                self.mean[:] = 0.0
                self.std[:] = 1.0
        
        self.fitted = True
        return self
    
    def transform(self, spectrum: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Normalize spectrum. Invalid channels remain zero.
        Input:  spectrum (257,), valid_mask (257,)
        Output: normalized spectrum (257,)
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before transform")
        
        # Convert to numpy for processing
        spectrum_np = spectrum.numpy()
        valid_mask_np = valid_mask.numpy()
        
        # Normalize only valid channels
        normalized_spectrum = spectrum_np.copy()
        normalized_spectrum[valid_mask_np] = (spectrum_np[valid_mask_np] - self.mean[valid_mask_np]) / self.std[valid_mask_np]
        
        # Convert back to tensor
        return torch.from_numpy(normalized_spectrum).float()
    
    def inverse_transform(self, spectrum: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Denormalize spectrum back to original scale.
        Input:  spectrum (257,), valid_mask (257,)
        Output: denormalized spectrum (257,)
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before inverse_transform")
        
        # Convert to numpy for processing
        spectrum_np = spectrum.numpy()
        valid_mask_np = valid_mask.numpy()
        
        # Denormalize only valid channels
        denormalized_spectrum = spectrum_np.copy()
        denormalized_spectrum[valid_mask_np] = (spectrum_np[valid_mask_np] * self.std[valid_mask_np]) + self.mean[valid_mask_np]
        
        # Convert back to tensor
        return torch.from_numpy(denormalized_spectrum).float()
    
    def save(self, path: Path) -> None:
        """Save mean and std arrays as .npz file."""
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before saving")
        
        np.savez_compressed(path, mean=self.mean, std=self.std)
    
    @classmethod
    def load(cls, path: Path) -> 'SpectralNormalizer':
        """Load from .npz file."""
        data = np.load(path)
        normalizer = cls()
        normalizer.mean = data['mean']
        normalizer.std = data['std']
        normalizer.fitted = True
        return normalizer


def transmittance_to_absorbance(
    spectrum: torch.Tensor,
    valid_mask: torch.Tensor,
    clip_min: float = 1e-6,
) -> torch.Tensor:
    """Convert transmittance to absorbance: A = -log10(clip(T, clip_min, inf)).
    Invalid channels remain zero.
    Input/Output: (257,) or (B, 257)
    """
    # Handle both 1D and 2D tensors
    original_shape = spectrum.shape
    if len(original_shape) == 1:
        spectrum_2d = spectrum.unsqueeze(0)  # (1, 257)
        valid_mask_2d = valid_mask.unsqueeze(0)  # (1, 257)
    else:
        spectrum_2d = spectrum
        valid_mask_2d = valid_mask
    
    # Clip transmittance to avoid log(0) or log(negative)
    clipped_spectrum = torch.clamp(spectrum_2d, min=clip_min)
    
    # Convert to absorbance: A = -log10(T)
    absorbance = -torch.log10(clipped_spectrum)
    
    # Zero out invalid channels
    absorbance = absorbance * valid_mask_2d.float()
    
    # Return in original shape
    if len(original_shape) == 1:
        return absorbance.squeeze(0)
    else:
        return absorbance


# Example usage:
# normalizer = SpectralNormalizer()
# normalizer.fit(training_dataset)
# normalized_spectrum = normalizer.transform(spectrum, valid_mask)
# absorbance_spectrum = transmittance_to_absorbance(spectrum, valid_mask)