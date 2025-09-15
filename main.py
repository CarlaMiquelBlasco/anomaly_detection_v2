import os
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

# Config
from config import (
    DEVICE, DEFAULTS, META_VARIABLES, SIGNAL_CLASSES,
    BINARY_PATTERNS, CATEGORICAL_PATTERNS, INTEGER_PATTERNS
)

# Core functionality
from utils.preprocessing import data_clean, split_kin_meta, to_tensor, event_wise_anomaly_score
from utils.normalization import normalizer, check_normalization_issues
from utils.io import save_model_snapshot, load_model_and_norm, apply_saved_norm

# Training modules
from training.ae_trainer import train_ae
from training.vae_trainer import train_vae

# Model classes
from models.autoencoder import Autoencoder
from models.vae import VariationalAutoencoder

# Utility functions
from utils.categoical import build_cat_maps_and_targets, build_index_masks

# Inference
from inference.run_inference import run_inference

# Plotting
from visualization import plotter

# Significance utilities
from utils.asimov_utilities import (
    compute_asimov_significance,
    check_negative_weights,
    exposure_scale_from_all_bg,
)

# -------------------
# Command-line args
# -------------------
parser = argparse.ArgumentParser()
for k, v in DEFAULTS.items():
    arg_type = type(v) if v is not None else str
    if isinstance(v, bool):
        parser.add_argument(f"--{k}", type=lambda x: x.lower() == 'true', default=v)
    else:
        parser.add_argument(f"--{k}", type=arg_type, default=v)
args = parser.parse_args()

# -------------------
# Constants & Config
# -------------------
folder = {"standard": "AE", "variational": "VAE"}[args.architecture]

# -------------------
# Pipeline Info
# -------------------
print("========== Anomaly Detection Pipeline ==========")
print(f"Architecture : {args.architecture.upper()}")
print(f"Latent size : {args.latent_size}")
print(f"Learning rate : {args.lr}")
print(f"Epochs : {args.epochs}")
print(f"Batch size : {args.batch_size}")
print(f"Beta (VAE only) : {args.beta}")
print(f"Mode : {args.mode.upper()}")
print(f"Checkpoint : {args.checkpoint if args.checkpoint else 'None'}")
print(f"Mix Loss : {args.mix_loss}")
print("================================================\n")

# -------------------
# Load & clean data
# -------------------
df = pd.read_csv(DEFAULTS.get("data_path", "/home/cblasco/thesis/data/2tau_full_additional_variables.csv"))
df = data_clean(df, meta_variables=META_VARIABLES)
sgns = df[df.signalOrigin != "-999"].reset_index(drop=True)
bkgs = df[df.signalOrigin == "-999"]

# Split background into train/val/test
bkg_count = len(bkgs)
train, valid, test = (
    bkgs.iloc[:3*bkg_count//5],
    bkgs.iloc[3*bkg_count//5:4*bkg_count//5],
    bkgs.iloc[4*bkg_count//5:]
)
train, valid, test = map(lambda x: x.reset_index(drop=True), [train, valid, test])

# Split into kinematic + metadata
train_kin, train_meta = split_kin_meta(train, META_VARIABLES)
valid_kin, valid_meta = split_kin_meta(valid, META_VARIABLES)
test_kin, test_meta = split_kin_meta(test, META_VARIABLES)
sgns_kin, sgns_meta = split_kin_meta(sgns, META_VARIABLES)

# Detect integere, binary and categorical columns
integer_cols = [c for c in train_kin.columns if c.startswith(INTEGER_PATTERNS)]
binary_cols = [c for c in train_kin.columns if c.startswith(BINARY_PATTERNS)]
categorical_cols = [c for c in train_kin.columns if c.startswith(CATEGORICAL_PATTERNS)]
continuous_cols = [c for c in train_kin.columns if c not in set(binary_cols + categorical_cols + integer_cols)]
if args.mix_loss:
    exclude_from_norm = list(set(binary_cols + categorical_cols + integer_cols))
else:
    exclude_from_norm = None

# Normalize (Z-score or load from checkpoint)
print("Normalizing data...")
if args.mode == "train":
    train_kin, valid_kin, test_kin, sgns_kin, inverse_map = normalizer(
        train_kin, valid_kin, test_kin, sgns_kin,
        method="Z_score_epsilon", exclude_cols=exclude_from_norm
    )
else:
    print("Loading model and normalization from checkpoint...")
    model, ckpt, feat_names, means, stds = load_model_and_norm(
        args.checkpoint or f"../checkpoints/{folder}/best_model.pt", DEVICE)
    train_kin = train_kin[feat_names]  # to preserve shapes
    valid_kin = valid_kin[feat_names]
    test_kin = apply_saved_norm(test_kin[feat_names], feat_names, means, stds)
    sgns_kin = apply_saved_norm(sgns_kin[feat_names], feat_names, means, stds)
    inverse_map = (pd.Series(means), pd.Series(stds))

# Convert weights and categorical targets
train_weights = torch.tensor(train_meta["totalweight"].values, dtype=torch.float32, device=DEVICE)
valid_weights = torch.tensor(valid_meta["totalweight"].values, dtype=torch.float32, device=DEVICE)

cat_value_to_index, cat_index_to_value, cat_class_counts, cat_targets_train, cat_targets_valid = build_cat_maps_and_targets(
    train_kin, valid_kin, test_kin, sgns_kin, categorical_cols, DEVICE
)

# Convert tensors
train_data, valid_data, test_data, signal_data = map(lambda df: to_tensor(df, DEVICE), [train_kin, valid_kin, test_kin, sgns_kin])
train_tensor = TensorDataset(train_data, train_weights, cat_targets_train)
valid_tensor = TensorDataset(valid_data, valid_weights, cat_targets_valid)
test_tensor = TensorDataset(test_data)
signal_tensor = TensorDataset(signal_data)

# Build dataloaders
dataloaders = {
    "train": DataLoader(train_tensor, batch_size=args.batch_size, shuffle=False),
    "valid": DataLoader(valid_tensor, batch_size=args.batch_size, shuffle=False),
    "test": DataLoader(test_tensor, batch_size=args.batch_size, shuffle=False),
    "signal": DataLoader(signal_tensor, batch_size=args.batch_size, shuffle=False),
}

# Build loss masks and model
if args.mix_loss:
    cat_spec, binary_idx, categorical_idx, continuous_idx, integer_idx = build_index_masks(
        list(train_kin.columns), binary_cols, categorical_cols, integer_cols, cat_class_counts, DEVICE
    )
else:
    cat_spec, binary_idx, categorical_idx, continuous_idx, integer_idx = None, None, None, None, None


input_size = train_data.shape[1]
network_structure = {
    "standard": [input_size, 200, 100, args.latent_size],
    "variational": [input_size, 100, 50, args.latent_size]
}[args.architecture]

if args.mode == "train":
    print("Training model...")
    save_model_snapshot(args.architecture, args.lr, args.epochs, args.batch_size,
                        input_size, args.latent_size, network_structure,
                        savepath=f"../plots/{folder}/model.txt")
    if args.architecture == "standard":
        model = Autoencoder(network_structure, cat_out_dims=cat_spec).to(DEVICE)
        model, train_losses, valid_losses = train_ae(
            model, dataloaders["train"], dataloaders["valid"],
            args.epochs, args.lr, args.mix_loss, DEVICE,
            continuous_idx=continuous_idx, binary_idx=binary_idx, categorical_idx=categorical_idx, integer_idx=integer_idx
        )
    else:
        model = VariationalAutoencoder(network_structure).to(DEVICE)
        model, train_losses, valid_losses, mu_values, logvar_values = train_vae(
            model, dataloaders["train"], dataloaders["valid"], args.epochs, args.lr, args.beta, DEVICE
        )

    # Save model
    save_path = f"../checkpoints/{folder}/best_model.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"Saving trained model to {save_path}...")
    torch.save({
        "architecture": args.architecture,
        "network_structure": network_structure,
        "latent_size": args.latent_size,
        "state_dict": model.state_dict(),
        "cat_out_dims": cat_spec,
        "normalization": {
            "method": "Z_score_epsilon",
            "means": inverse_map[0].to_dict(),
            "stds": inverse_map[1].to_dict(),
            "feature_names": list(train_kin.columns),
        },
        "meta_variables": META_VARIABLES,
        "lr": args.lr,
        "epochs": args.epochs,
        "beta": args.beta,
        "best_valid_loss": float(min(valid_losses))
    }, f"../checkpoints/{folder}/best_model.pt")
else:
    print("Using loaded model from checkpoint.")

# Inference & post-processing
test_reco, test_latent = run_inference(model, dataloaders["test"], args.architecture, DEVICE,
                                       name_to_idx={k: i for i, k in enumerate(train_kin.columns)},mix_loss=args.mix_loss,
                                       binary_idx=binary_idx, categorical_idx=categorical_idx,
                                       cat_index_to_value=cat_index_to_value)

signal_reco, signal_latent = run_inference(model, dataloaders["signal"], args.architecture, DEVICE,
                                           name_to_idx={k: i for i, k in enumerate(train_kin.columns)},mix_loss=args.mix_loss,
                                           binary_idx=binary_idx, categorical_idx=categorical_idx,
                                           cat_index_to_value=cat_index_to_value)

with torch.no_grad():
    # Use same inputs as used in inference
    test_inputs = test_data.cpu()  # Already normalized
    test_outputs = test_reco       # Also normalized

    # Compute per-feature absolute error
    abs_error = torch.abs(test_outputs - test_inputs)
    mean_abs_error = abs_error.mean(dim=0).numpy()  # shape: (num_features,)


    ## DEBUG: Print worst offenders ##
    feature_names = list(train_kin.columns)
    print("\n=== Top 10 worst reconstructed features ===")
    for idx in mean_abs_error.argsort()[::-1][:10]:
        print(f"{feature_names[idx]:<30} | MAE = {mean_abs_error[idx]:.6f}")

# Recombine and score
test_df = pd.concat([test_kin, test_meta], axis=1)
test_df[[f"reco_{col}" for col in test_kin.columns]] = test_reco.numpy()
event_wise_anomaly_score(test_df)

signal_df = pd.concat([sgns_kin, sgns_meta], axis=1)
signal_df[[f"reco_{col}" for col in sgns_kin.columns]] = signal_reco.numpy()
event_wise_anomaly_score(signal_df)

# Asimov significance
check_negative_weights(test_df, label="TEST BG", wcol="totalweight")
check_negative_weights(signal_df, label="ALL SIGNAL", wcol="totalweight")
frac_test = exposure_scale_from_all_bg(test_meta, bkgs)
result = compute_asimov_significance(test_df, signal_df, score_col="L2", exposure_scale=frac_test)

# Plotting
plot_dir = f"../plots/{folder}"
os.makedirs(plot_dir, exist_ok=True)

if args.mode == "train":
    plotter.plot_losses(train_losses, valid_losses, folder=folder, architecture=args.architecture)

plotter.individual_reco_losses(test_df, folder=folder, data_type="test", architecture=args.architecture)
plotter.reco_error_per_feature_mae(train_kin,  mean_abs_error, out = plot_dir)
plotter.plot_reco_loss_with_cut_99th(test_df, signal_df, out=f"{plot_dir}/reco_loss_with_cut_lim99th.png")
plotter.plot_bg_survival_with_cut(test_df, score_col="L2", wcol="totalweight", bg_survival=0.10,
                                  threshold=result['threshold'], out_path=f"{plot_dir}/bg_survival_with_cut.pdf")

plotter.histogram_comparison(test_df, folder=folder, data_type="test", architecture=args.architecture)
plotter.histogram_comparison_separate(test_df, folder=folder, data_type="test", architecture=args.architecture)
plotter.histogram_comparison(signal_df, folder=folder, data_type="signal", architecture=args.architecture)

plotter.latent_space_histograms(pd.DataFrame(test_latent), folder=folder, data_type="test", architecture=args.architecture)
plotter.correlations(signal_df, META_VARIABLES, folder=folder, data_type="signal", architecture=args.architecture)
plotter.correlations(test_df, META_VARIABLES, folder=folder, data_type="test", architecture=args.architecture)
plotter.anomaly_comparison(test_df, signal_df, SIGNAL_CLASSES, folder, args.architecture)
plotter.anomaly_comparison_multi(test_df, signal_df, SIGNAL_CLASSES, folder, args.architecture)

if args.all_plots:
    plotter.tSNE_2D(pd.DataFrame(test_latent), test_meta,
                    pd.DataFrame(signal_latent), sgns_meta,
                    SIGNAL_CLASSES, folder, space="latent", architecture=args.architecture)

    plotter.tSNE_2D_common_bkg(pd.DataFrame(test_latent), test_meta,
                               pd.DataFrame(signal_latent), sgns_meta,
                               SIGNAL_CLASSES, folder, space="latent", architecture=args.architecture)

    plotter.density_comparison(test_df, folder=folder, data_type="test", architecture=args.architecture)
    plotter.density_comparison(signal_df, folder=folder, data_type="signal", architecture=args.architecture)

if args.architecture == "variational" and args.mode == "train":
    plotter.latent_space_plotter(mu_values, logvar_values)

print("Job complete. Results saved in:", plot_dir)
