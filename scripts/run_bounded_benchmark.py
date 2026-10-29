#!/usr/bin/env python3
"""
Bounded Benchmark: Random-Point MAE vs Contiguous-Span MAE vs Classical Baselines
on 1,000 distinct-group held-out validation spectra.
"""

import sys
import os
import time
import json
import csv
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

# Configure headless matplotlib cache
os.environ['MPLCONFIGDIR'] = str(Path('.matplotlib_cache').resolve())
Path('.matplotlib_cache').mkdir(exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.models.encoder import SpectralTransformerEncoder
from src.models.mae import MaskedSpectralAutoencoder
from src.data.split import create_group_split


def linear_interp_baseline(spectrum: np.ndarray, valid_mask: np.ndarray, artificial_mask: np.ndarray) -> np.ndarray:
    """Perform 1D linear interpolation using only visible valid channels.

    Guarantees:
    - Never interpolates through originally invalid channels.
    - Treats invalid placeholders as missing/unmeasured.
    - Extrapolates/clamps exterior channels to nearest valid endpoint.
    - If no visible valid channels exist, defaults to 0.0.
    """
    pred = np.full_like(spectrum, np.nan)
    visible_valid_ch = np.where(~artificial_mask & valid_mask)[0]
    masked_valid_ch = np.where(artificial_mask & valid_mask)[0]

    if len(masked_valid_ch) == 0:
        return pred
    if len(visible_valid_ch) == 0:
        pred[masked_valid_ch] = 0.0
        return pred
    if len(visible_valid_ch) == 1:
        pred[masked_valid_ch] = spectrum[visible_valid_ch[0]]
        return pred

    order = np.argsort(visible_valid_ch)
    x_vis = visible_valid_ch[order]
    y_vis = spectrum[x_vis]

    interp_vals = np.interp(masked_valid_ch, x_vis, y_vis)
    pred[masked_valid_ch] = interp_vals
    return pred


def main():
    print("=" * 80)
    print("Starting Bounded Benchmark & Pilot Evaluation")
    print("=" * 80)

    output_dir = Path("outputs/m1_benchmark")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset splits and disjoint validation set selection
    data_dir = Path("Internship_Spectra_3M/data")
    splits = create_group_split(data_dir, seed=42)
    train_groups = set(splits['train'])
    val_groups = set(splits['val'])

    print(f"Total train groups: {len(train_groups)}, val groups: {len(val_groups)}")

    # Load 1,000 distinct-group validation spectra (1 row per distinct group)
    val_spectra_list = []
    val_masks_list = []
    val_gids_list = []
    seen_val_gids = set()

    for h5_name in ["spectra_0000.h5", "spectra_0001.h5"]:
        with h5py.File(data_dir / h5_name, "r") as f:
            gids = f["group_id"][:]
            sp = f["spectra"][:]
            vm = f["valid_mask"][:].astype(bool)
            wavenumbers = f["wavenumbers"][:]

            for idx in range(len(gids)):
                gid = int(gids[idx])
                if gid in val_groups and gid not in seen_val_gids:
                    seen_val_gids.add(gid)
                    val_spectra_list.append(sp[idx])
                    val_masks_list.append(vm[idx])
                    val_gids_list.append(gid)
                    if len(val_spectra_list) >= 1000:
                        break
        if len(val_spectra_list) >= 1000:
            break

    val_spectra = torch.from_numpy(np.stack(val_spectra_list)).float()
    val_masks = torch.from_numpy(np.stack(val_masks_list)).bool()
    print(f"Loaded {len(val_spectra)} held-out validation spectra across {len(seen_val_gids)} distinct groups.")

    # Load 2,000 distinct-group training spectra for normalizer & bounded training
    train_spectra_list = []
    train_masks_list = []
    seen_train_gids = set()

    for h5_name in ["spectra_0000.h5", "spectra_0001.h5"]:
        with h5py.File(data_dir / h5_name, "r") as f:
            gids = f["group_id"][:]
            sp = f["spectra"][:]
            vm = f["valid_mask"][:].astype(bool)

            for idx in range(len(gids)):
                gid = int(gids[idx])
                if gid in train_groups and gid not in seen_train_gids:
                    seen_train_gids.add(gid)
                    train_spectra_list.append(sp[idx])
                    train_masks_list.append(vm[idx])
                    if len(train_spectra_list) >= 2000:
                        break
        if len(train_spectra_list) >= 2000:
            break

    train_spectra = torch.from_numpy(np.stack(train_spectra_list)).float()
    train_masks = torch.from_numpy(np.stack(train_masks_list)).bool()
    print(f"Loaded {len(train_spectra)} training spectra across {len(seen_train_gids)} distinct groups.")

    # 2. Fit Per-Channel Normalization STRICTLY on Training Set
    train_valid_counts = train_masks.sum(dim=0).float().clamp(min=1.0)
    ch_mean = (train_spectra * train_masks.float()).sum(dim=0) / train_valid_counts
    ch_variance = (((train_spectra - ch_mean) ** 2) * train_masks.float()).sum(dim=0) / train_valid_counts
    ch_std = torch.sqrt(ch_variance).clamp(min=1e-4)

    # Save normalizer statistics
    np.savez(output_dir / "normalizer_stats.npz", mean=ch_mean.numpy(), std=ch_std.numpy())

    norm_train_spectra = (train_spectra - ch_mean) / ch_std * train_masks.float()
    norm_val_spectra = (val_spectra - ch_mean) / ch_std * val_masks.float()

    train_mean_spectrum = ch_mean.clone().numpy()

    # 3. Model Architecture Setup
    def build_mae(strategy: str) -> MaskedSpectralAutoencoder:
        enc = SpectralTransformerEncoder(
            num_channels=257,
            patch_size=1,
            embed_dim=64,
            num_heads=4,
            num_layers=2,
            ffn_dim=128
        )
        return MaskedSpectralAutoencoder(
            encoder=enc,
            mask_ratio=0.25,
            masking_strategy=strategy,
            decoder_dim=32,
            decoder_layers=1
        )

    # 4. Training Bounded Pilot (100 steps each, tracking throughput and curves)
    models = {
        "random": build_mae("random"),
        "span": build_mae("span")
    }

    train_histories = {}
    throughput_info = {}

    batch_size = 32
    num_steps = 100

    print("\n--- Training Bounded Pilots (100 steps, batch size 32) ---")
    for strat, model in models.items():
        torch.manual_seed(42)
        opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()

        loss_curve = []
        start_time = time.time()

        for step in range(num_steps):
            indices = torch.randint(0, len(norm_train_spectra), (batch_size,))
            sp_b = norm_train_spectra[indices]
            vm_b = train_masks[indices]

            opt.zero_grad()
            out = model(sp_b, vm_b)
            loss = out['loss']
            loss.backward()
            opt.step()
            loss_curve.append(loss.item())

        elapsed = time.time() - start_time
        samples_processed = num_steps * batch_size
        throughput = samples_processed / elapsed

        train_histories[strat] = loss_curve
        throughput_info[strat] = {
            "elapsed_seconds": elapsed,
            "samples_processed": samples_processed,
            "samples_per_second": throughput
        }
        print(f"[{strat.upper()}] Processed {samples_processed} samples in {elapsed:.2f}s ({throughput:.1f} samples/s). Final train loss: {loss_curve[-1]:.4f}")

    # 5. Deterministic Validation Benchmark on 1,000 held-out spectra
    # We test both masking evaluation regimes: random-masking and span-masking
    benchmark_results = []
    
    # Pre-generate deterministic masks for validation set for both strategies
    eval_strategies = ["random", "span"]
    
    for eval_strat in eval_strategies:
        print(f"\n--- Evaluating on 1,000 Validation Spectra under [{eval_strat.upper()}] Masking ---")

        # Collect metrics across all 1000 spectra
        targets_raw = []
        targets_norm = []

        preds_mae_raw = {m: [] for m in models}
        preds_mae_norm = {m: [] for m in models}

        preds_sample_mean_raw = []
        preds_train_mean_raw = []
        preds_interp_raw = []

        for i in range(len(val_spectra)):
            torch.manual_seed(10000 + i)
            sp_raw = val_spectra[i:i+1]
            sp_norm = norm_val_spectra[i:i+1]
            vm = val_masks[i:i+1]

            # Generate evaluation mask with specified strategy
            # Use a dummy model call to extract exact mask
            temp_mae = models[eval_strat]
            temp_mae.eval()
            with torch.no_grad():
                out_ref = temp_mae(sp_norm, vm)
                mask = out_ref['mask']
                mv = mask & vm

            t_r = sp_raw[mv].numpy()
            t_n = sp_norm[mv].numpy()
            targets_raw.extend(t_r)
            targets_norm.extend(t_n)

            # 1. MAE models evaluation
            for m_name, m_obj in models.items():
                m_obj.eval()
                with torch.no_grad():
                    # Pass unmasked tokens to encoder and reconstruct
                    # Use exact same mask
                    enc_tokens = m_obj.encoder(sp_norm, vm)
                    dec_tokens = m_obj.decoder_embed(enc_tokens)
                    mask_tokens_expanded = m_obj.mask_token.unsqueeze(0).unsqueeze(0).expand(1, m_obj.num_tokens, -1)
                    combined_tokens = torch.where((~mask & vm).unsqueeze(-1), dec_tokens, mask_tokens_expanded)
                    combined_tokens = combined_tokens + m_obj.decoder_pos_encoding.unsqueeze(0)
                    dec = m_obj.decoder_layers(combined_tokens)
                    pred_n = (m_obj.decoder_pred(dec).squeeze(-1) * vm.float())
                    pred_r = pred_n * ch_std.unsqueeze(0) + ch_mean.unsqueeze(0)

                    preds_mae_norm[m_name].extend(pred_n[mv].numpy())
                    preds_mae_raw[m_name].extend(pred_r[mv].numpy())

            # 2. Same-Sample Mean Baseline
            uv = (~mask) & vm
            sm_val = sp_raw[uv].mean().item() if uv.sum() > 0 else 0.0
            preds_sample_mean_raw.extend(np.full_like(t_r, sm_val))

            # 3. Training-Set Mean Baseline
            preds_train_mean_raw.extend(train_mean_spectrum[mv[0].numpy()])

            # 4. Linear Interpolation Baseline
            p_interp = linear_interp_baseline(sp_raw[0].numpy(), vm[0].numpy(), mask[0].numpy())
            preds_interp_raw.extend(p_interp[mv[0].numpy()])

        # Convert to numpy
        t_raw_arr = np.array(targets_raw)
        t_norm_arr = np.array(targets_norm)

        methods_raw = {
            "Linear Interpolation": np.array(preds_interp_raw),
            "Same-Sample Mean": np.array(preds_sample_mean_raw),
            "Training-Set Mean": np.array(preds_train_mean_raw),
            "Random-Point MAE (100 steps)": np.array(preds_mae_raw["random"]),
            "Contiguous-Span MAE (100 steps)": np.array(preds_mae_raw["span"]),
        }

        # Calculate statistics
        ref_mse = np.mean((methods_raw["Same-Sample Mean"] - t_raw_arr) ** 2)

        for m_name, preds_arr in methods_raw.items():
            diff = preds_arr - t_raw_arr
            mse = float(np.mean(diff ** 2))
            rmse = float(np.sqrt(mse))
            ratio = float(ref_mse / (mse + 1e-12))

            # In normalized space if available
            if "MAE" in m_name:
                strat_key = "random" if "Random" in m_name else "span"
                norm_p = np.array(preds_mae_norm[strat_key])
                norm_mse = float(np.mean((norm_p - t_norm_arr) ** 2))
            else:
                norm_mse = None

            record = {
                "eval_strategy": eval_strat,
                "method": m_name,
                "target_space": "raw_transmittance",
                "pred_min": float(np.min(preds_arr)),
                "pred_max": float(np.max(preds_arr)),
                "pred_mean": float(np.mean(preds_arr)),
                "pred_std": float(np.std(preds_arr)),
                "mse_raw": mse,
                "rmse_raw": rmse,
                "mse_normalized": norm_mse,
                "improvement_vs_mean_baseline": ratio
            }
            benchmark_results.append(record)
            print(f"  {m_name:32s} | MSE: {mse:.6f} | RMSE: {rmse:.4f} | Ratio: {ratio:.2f}x")

    # 6. Save benchmark metrics to CSV and JSON
    with open(output_dir / "validation_metrics.json", "w") as f:
        json.dump(benchmark_results, f, indent=2)

    with open(output_dir / "validation_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(benchmark_results[0].keys()))
        writer.writeheader()
        writer.writerows(benchmark_results)

    # 7. Generate Training Curve Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_histories["random"], label="Random-Point MAE", color="tab:blue")
    ax.plot(train_histories["span"], label="Contiguous-Span MAE", color="tab:orange")
    ax.set_title("Training Loss Curve (100 Bounded Steps on Normalized Transmittance)")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Reconstruction MSE (Normalized Space)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 8. Generate Baseline vs MAE Comparison Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, strat in zip((ax1, ax2), ("random", "span")):
        strat_records = [r for r in benchmark_results if r["eval_strategy"] == strat]
        names = [r["method"].replace(" (100 steps)", "") for r in strat_records]
        mses = [r["mse_raw"] for r in strat_records]
        colors = ["#2ca02c", "#7f7f7f", "#bcbd22", "#1f77b4", "#ff7f0e"]

        bars = ax.barh(names, mses, color=colors)
        ax.set_xlabel("Reconstruction MSE (Raw Transmittance)")
        ax.set_title(f"Evaluation: {strat.capitalize()} Masking (25%)")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3, which="both")
        for bar in bars:
            val = bar.get_width()
            ax.text(val * 1.1, bar.get_y() + bar.get_height() / 2, f"{val:.5f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "baseline_comparison_barchart.png", dpi=150)
    plt.close(fig)

    # 9. Generate Representative Reconstruction Plots for both strategies
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    sample_idx = 0
    sp_raw = val_spectra[sample_idx:sample_idx+1]
    sp_norm = norm_val_spectra[sample_idx:sample_idx+1]
    vm = val_masks[sample_idx:sample_idx+1]
    wn = wavenumbers

    for ax, strat, title in zip(axes, ("random", "span"), ("Random-Point Masking (25%)", "Contiguous-Span Masking (25%)")):
        torch.manual_seed(123)
        temp_mae = models[strat]
        temp_mae.eval()
        with torch.no_grad():
            out = temp_mae(sp_norm, vm)
            mask = out['mask'][0].numpy()
            vm_np = vm[0].numpy()
            pred_r = (out['pred'] * ch_std.unsqueeze(0) + ch_mean.unsqueeze(0))[0].numpy()
            true_r = sp_raw[0].numpy()

            # Plot full ground truth
            ax.plot(wn[vm_np], true_r[vm_np], color="black", lw=1.2, label="Ground Truth", alpha=0.8)

            # Highlight masked positions
            mv_np = mask & vm_np
            ax.scatter(wn[mv_np], true_r[mv_np], color="red", s=18, label="Masked Targets", zorder=3, alpha=0.7)
            ax.plot(wn[mv_np], pred_r[mv_np], "o-", color="tab:blue", ms=4, lw=1.2, label="MAE Reconstruction", alpha=0.9)

            # Linear interpolation prediction
            p_interp = linear_interp_baseline(true_r, vm_np, mask)
            ax.plot(wn[mv_np], p_interp[mv_np], "--", color="green", lw=1.2, label="Linear Interpolation", alpha=0.8)

            ax.set_title(f"Sample 0: {title}")
            ax.set_ylabel("Transmittance")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="lower left", fontsize=8)

    axes[1].set_xlabel("Wavenumber (cm⁻¹)")
    fig.tight_layout()
    fig.savefig(output_dir / "representative_reconstruction_overlays.png", dpi=150)
    plt.close(fig)

    print("\n[SUCCESS] Generated all plots and metrics in:", output_dir)
    return True


if __name__ == "__main__":
    main()
