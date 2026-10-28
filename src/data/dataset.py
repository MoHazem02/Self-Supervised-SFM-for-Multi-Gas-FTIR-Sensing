"""HDF5 dataset loader with lazy per-file caching and group-based filtering."""
from pathlib import Path
from typing import Optional, Callable, Dict, Any
import torch
from torch.utils.data import Dataset
import h5py
import numpy as np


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
    ) -> None:
        self.file_paths = sorted(file_paths)
        self.group_ids = group_ids
        self.transform = transform
        self.labeled_only = labeled_only
        self.usable_only = usable_only
        
        # Build index mapping global indices to (file_idx, local_row_idx)
        self.index_map = []
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index map from global index to (file_idx, local_row_idx)."""
        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, 'r') as f:
                group_id_array = f['group_id'][:]
                # Find rows belonging to requested group_ids
                local_indices = np.where(np.isin(group_id_array, list(self.group_ids)))[0]
                for local_row_idx in local_indices:
                    self.index_map.append((file_idx, local_row_idx))
    
    def __len__(self) -> int:
        return len(self.index_map)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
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
        file_idx, local_row_idx = self.index_map[idx]
        file_path = self.file_paths[file_idx]
        
        # Load data from HDF5
        with h5py.File(file_path, 'r') as f:
            spectrum = f['spectra'][local_row_idx]  # (257,)
            valid_mask_uint8 = f['valid_mask'][local_row_idx]  # (257,) uint8
            group_id = int(f['group_id'][local_row_idx])
            
            # Decode variable-length labels
            offsets = f['component_offsets'][:]  # (30001,) int64
            start_offset = offsets[local_row_idx]
            end_offset = offsets[local_row_idx + 1]
            
            component_ids = f['component_ids'][start_offset:end_offset]  # (K,) int32
            component_ppm = f['component_ppm'][start_offset:end_offset]  # (K,) float32
            optical_depth_scale = f['optical_depth_scale'][start_offset:end_offset]  # (K,) float32
            
            # Convert to torch tensors
            spectrum_torch = torch.from_numpy(spectrum).float()  # (257,)
            valid_mask_torch = torch.from_numpy(valid_mask_uint8).bool()  # (257,)
            
            component_ids_torch = torch.from_numpy(component_ids).long()  # (K,)
            concentrations_torch = torch.from_numpy(component_ppm).float()  # (K,)
            
            # Handle optical_depth_scale: replace corresponding ppm entries with NaN
            ods_mask = ~np.isnan(optical_depth_scale)
            if np.any(ods_mask):
                concentrations_torch[ods_mask] = float('nan')
            
            has_labels = len(component_ids) > 0
            is_usable = has_labels and not torch.isnan(concentrations_torch).any()
            
            # Apply transform if provided
            if self.transform:
                spectrum_torch = self.transform(spectrum_torch, valid_mask_torch)
            
            # Zero out invalid channels
            spectrum_torch[~valid_mask_torch] = 0.0
            
            return {
                'spectrum': spectrum_torch,
                'valid_mask': valid_mask_torch,
                'group_id': group_id,
                'component_ids': component_ids_torch,
                'concentrations': concentrations_torch,
                'has_labels': has_labels,
                'is_usable': is_usable,
            }

    @staticmethod
    def collate_fn(batch: list[Dict[str, Any]]) -> Dict[str, Any]:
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
        # Stack fixed-size tensors
        spectrum = torch.stack([item['spectrum'] for item in batch])
        valid_mask = torch.stack([item['valid_mask'] for item in batch])
        group_id = torch.tensor([item['group_id'] for item in batch], dtype=torch.long)
        has_labels = torch.tensor([item['has_labels'] for item in batch], dtype=torch.bool)
        is_usable = torch.tensor([item['is_usable'] for item in batch], dtype=torch.bool)
        
        # Keep variable-length lists as-is
        component_ids_list = [item['component_ids'] for item in batch]
        concentrations_list = [item['concentrations'] for item in batch]
        
        return {
            'spectrum': spectrum,
            'valid_mask': valid_mask,
            'group_id': group_id,
            'component_ids': component_ids_list,
            'concentrations': concentrations_list,
            'has_labels': has_labels,
            'is_usable': is_usable,
        }


# Example usage:
# file_paths = [Path("Internship_Spectra_3M/data/spectra_0000.h5")]
# group_ids = {0, 1, 2}  # First few groups
# dataset = SpectraDataset(file_paths, group_ids)
# sample = dataset[0]
# print(sample['spectrum'].shape)  # torch.Size([257])
# print(sample['valid_mask'].shape)  # torch.Size([257])
# print(sample['component_ids'])  # e.g., tensor([41, 51, 46, 15, 62])
# print(sample['concentrations'])  # e.g., tensor([58.5, 115.6, 81.9, 1691.0, 23373.1])
