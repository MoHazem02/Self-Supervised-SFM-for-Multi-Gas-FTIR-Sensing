"""Group-aware train/val/test splitting utilities."""
from pathlib import Path
import numpy as np
from typing import Dict, Set


def create_group_split(
    data_dir: Path,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, Set[int]]:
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
    total_groups = 1_000_000
    group_ids = np.arange(total_groups)
    
    # Shuffle deterministically
    rng = np.random.default_rng(seed)
    rng.shuffle(group_ids)
    
    # Compute split sizes
    train_size = int(ratios[0] * total_groups)
    val_size = int(ratios[1] * total_groups)
    
    train_ids = set(group_ids[:train_size].tolist())
    val_ids = set(group_ids[train_size:train_size + val_size].tolist())
    test_ids = set(group_ids[train_size + val_size:].tolist())
    
    return {
        'train': train_ids,
        'val': val_ids,
        'test': test_ids,
    }


def sample_labeled_subset(
    group_ids: set[int],
    fraction: float,
    seed: int = 42,
) -> set[int]:
    """Sample a fraction of group_ids for the labeled training subset.
    
    Returns a subset of group_ids. All 3 rows per group are included.
    """
    group_list = sorted(list(group_ids))
    rng = np.random.default_rng(seed)
    num_samples = int(len(group_list) * fraction)
    sampled_groups = rng.choice(group_list, size=num_samples, replace=False)
    return set(sampled_groups.tolist())


# Example usage:
# splits = create_group_split(Path("Internship_Spectra_3M/data"))
# print({k: len(v) for k, v in splits.items()})  # {'train': 800000, 'val': 100000, 'test': 100000}
# labeled_train = sample_labeled_subset(splits['train'], 0.1)
# print(len(labeled_train))  # ~80000
