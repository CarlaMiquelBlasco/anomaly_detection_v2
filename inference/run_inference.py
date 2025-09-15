import torch
import numpy as np

from typing import Optional, Union

def run_inference(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    architecture: str,
    device: torch.device,
    name_to_idx: dict,
    mix_loss: bool,
    binary_idx: Optional[torch.Tensor] = None,
    categorical_idx: Optional[torch.Tensor] = None,
    cat_index_to_value: Optional[dict] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Run model inference, returning reconstructed outputs and latent representations.

    Supports both standard and variational autoencoders. Handles decoding of
    binary and categorical outputs.

    Parameters:
    - model: trained autoencoder or VAE model
    - loader: DataLoader for the dataset
    - architecture: model type, 'standard' or 'variational'
    - device: torch device (e.g., cpu or cuda)
    - name_to_idx: column name to index mapping
    - binary_idx: tensor of indices of binary columns (optional)
    - categorical_idx: tensor of indices of categorical columns (optional)
    - cat_index_to_value: dict mapping column name to class index → original value

    Returns:
    - Tuple: (reconstructed outputs, latent representations), both on CPU
    """
    reco, latents = [], []
    model.eval()
    debug = True
    if debug:
        try:
            mdev = next(model.parameters()).device
            mdtype = next(model.parameters()).dtype
        except StopIteration:
            mdev, mdtype = device, torch.float32
        print("=== run_inference: startup ===")
        print(f"Architecture: {architecture}")
        print(f"Model device: {mdev} | dtype: {mdtype}")
        print(f"Target device: {device}")
        if binary_idx is not None:
            print(f"Binary cols: {binary_idx.numel()}")
        if categorical_idx is not None:
            print(f"Categorical cols: {categorical_idx.numel()}")
        print("------------------------------")
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            inputs = batch[0].to(device)
            if debug and b_idx == 0:
                print(">> First batch peek (inputs)")
                print(f"Input shape: {tuple(inputs.shape)} | dtype: {inputs.dtype} | device: {inputs.device}")
                print(f"Input[0] stats: min={inputs[0].min().item():.4f} max={inputs[0].max().item():.4f} mean={inputs[0].mean().item():.4f}")


            if architecture == "standard":
                out = model(inputs)
                latents.append(model.encoder(inputs).cpu())
            elif architecture == "variational":
                out, mu, logvar = model(inputs)
                latents.append(mu.cpu())

            outputs, cat_logits = out if isinstance(out, tuple) else (out, {})
            # First-batch peek: raw outputs (before decoding)
            if debug and b_idx == 0:
                print(">> First batch peek (raw outputs)")
                print(f"Output shape: {tuple(outputs.shape)} | dtype: {outputs.dtype}")
                print(f"Output[0] stats: min={outputs[0].min().item():.4f} max={outputs[0].max().item():.4f} mean={outputs[0].mean().item():.4f}")
                if isinstance(cat_logits, dict) and len(cat_logits) > 0:
                    some_key = next(iter(cat_logits.keys()))
                    print(f"Cat logits keys (sample): {list(cat_logits.keys())[:5]} (showing first)")
                    print(f"Logits for col {some_key}: shape={tuple(cat_logits[some_key].shape)}")


            # Decode binary columns
            if mix_loss and binary_idx is not None and binary_idx.numel() > 0:
                outputs[:, binary_idx] = torch.sigmoid(outputs[:, binary_idx])

            # Decode categorical columns
            if mix_loss and categorical_idx is not None and categorical_idx.numel() > 0 and cat_index_to_value is not None:
                unk_stats = {}
                for col_idx in categorical_idx.tolist():
                    logits = cat_logits[str(col_idx)]
                    pred_id = torch.argmax(logits, dim=-1).cpu().numpy()

                    col_name = list(name_to_idx.keys())[list(name_to_idx.values()).index(col_idx)]
                    inv_map = cat_index_to_value[col_name]

                    restored_vals = []
                    unk_count = 0
                    for cid in pred_id:
                        val = inv_map.get(cid, "<UNK>")
                        if val == "<UNK>":
                            val = -999
                            unk_count += 1
                        restored_vals.append(val)

                    outputs[:, col_idx] = torch.tensor(restored_vals, dtype=outputs.dtype, device=outputs.device)

                    if unk_count > 0:
                        unk_stats[col_name] = unk_count

                #if len(unk_stats) > 0:
                #    print("[DEBUG] <UNK> predictions during inference:")
                #    for cname, count in unk_stats.items():
                #        print(f"    {cname}: {count} cases")
            # First-batch peek: decoded outputs
            if debug and b_idx == 0:
                k = min(5, outputs.shape[0])
                print(">> First batch peek (decoded outputs)")
                print(f"Decoded Output[0] stats: min={outputs[0].min().item():.4f} max={outputs[0].max().item():.4f} mean={outputs[0].mean().item():.4f}")
                if k > 0:
                    # print a few feature samples compactly (first row, first 10 features)
                    f_preview = min(10, outputs.shape[1])
                    print("Outputs[0, :10]:", outputs[0, :f_preview].detach().cpu().numpy())


            reco.append(outputs.cpu())

    reco = torch.cat(reco)
    latents = torch.cat(latents)

    # Summary
    if debug:
        print("\n=== inference summary ===")
        print(f"Reconstructed shape: {tuple(reco.shape)} | dtype: {reco.dtype}")
        print(f"Latent shape:        {tuple(latents.shape)} | dtype: {latents.dtype}")
        # Basic stats (guard for NaNs)
        if torch.isnan(reco).any():
            rmin = torch.min(reco[~torch.isnan(reco)])
            rmax = torch.max(reco[~torch.isnan(reco)])
            rmean = torch.mean(reco[~torch.isnan(reco)])
        else:
            rmin = torch.min(reco)
            rmax = torch.max(reco)
            rmean = torch.mean(reco)
        print(f"Reconstruction stats: min={rmin.item():.6f} max={rmax.item():.6f} mean={rmean.item():.6f}")
        # NaN check
        n_reco_nan = int(torch.isnan(reco).sum().item())
        n_lat_nan  = int(torch.isnan(latents).sum().item())
        if n_reco_nan or n_lat_nan:
            print(f"[WARN] NaNs detected → reco: {n_reco_nan}, latents: {n_lat_nan}")
        # Tiny preview
        k = min(5, reco.shape[0])
        if k > 0:
            print(f"First {k} rows, first 8 features (reco):")
            f_preview = min(8, reco.shape[1])
            print(reco[:k, :f_preview].numpy())
    return reco, latents
