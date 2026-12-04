"""Génère les 3 figures scientifiques du benchmark PCA vs Autoencoder vs t-SNE vs UMAP."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.benchmark import run_full_benchmark

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = PROJECT_ROOT / "images"

PAL = {
    "navy": "#0F172A", "slate": "#475569", "blue": "#2563EB",
    "teal": "#0D9488", "amber": "#F59E0B", "red": "#DC2626",
    "purple": "#7C3AED", "green": "#10B981", "grid": "#E2E8F0",
}
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#CBD5E1", "axes.titleweight": "bold",
    "axes.titlecolor": PAL["navy"], "font.family": "DejaVu Sans",
})


def generate_all(epochs: int = 160) -> dict:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    res = run_full_benchmark(ae_epochs=epochs, include_umap=True, seed=42)
    methods = res["methods"]
    embeddings = res["embeddings"]
    y = res["y"]
    X = res["X_norm"]
    ae = res["ae_model"]
    sens = res["sensitivity"]

    # 1. 2x2 Projections: PCA vs Deep Autoencoder vs t-SNE vs UMAP
    order = [m for m in ["PCA", "Deep Autoencoder", "t-SNE", "UMAP"] if m in embeddings]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.2))
    fig.suptitle("MNIST Digits (1 797 × 64) — Projections 2D : Linéaire vs Deep Learning vs Manifold", fontsize=14, fontweight="bold", color=PAL["navy"], y=0.98)
    cmap = plt.get_cmap("tab10")
    for ax, name in zip(axes.flat, order):
        emb = embeddings[name]
        m = methods[name]
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y, cmap=cmap, s=11, alpha=0.80, edgecolors="none")
        ax.set_title(
            f"{name}\nTrust.={m['trustworthiness']:.3f} · k-NN={m['knn_cv_accuracy']*100:.1f}% · ARI={m['kmeans_ari']:.3f} · Silh.={m['silhouette']:.3f}",
            fontsize=9.4,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")
    fig.subplots_adjust(right=0.90, wspace=0.14, hspace=0.22)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.70])
    cbar = fig.colorbar(sc, cax=cbar_ax, ticks=range(10))
    cbar.set_label("Chiffre manuscrit (0–9)")
    fig.savefig(IMG_DIR / "benchmark_4_methods_2d.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Multi-metric comparison + Hyperparameter sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.suptitle("Évaluation Quantitative Multi-Métriques & Sensibilité aux Hyperparamètres", fontsize=13.8, fontweight="bold", color=PAL["navy"], y=1.02)

    x = np.arange(len(order))
    w = 0.2
    metric_specs = [
        ("trustworthiness", "Trustworthiness (local)", PAL["blue"]),
        ("knn_cv_accuracy", "k-NN Acc. aval (CV 5-fold)", PAL["teal"]),
        ("kmeans_ari", "K-Means ARI (clustering)", PAL["purple"]),
        ("silhouette", "Silhouette (2D)", PAL["amber"]),
    ]
    for i, (key, lbl, col) in enumerate(metric_specs):
        vals = [methods[m][key] for m in order]
        bars = ax1.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=col)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PAL["navy"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(order, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(0, 1.24)
    ax1.set_ylabel("Score (0 → 1, plus haut = meilleur)")
    ax1.set_title("Benchmark comparatif sur 4 métriques scientifiques")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper center", ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", color=PAL["grid"])
    ax1.set_axisbelow(True)

    # Right: Hyperparameter sensitivity (Silhouette & Trustworthiness)
    ts_p = [d["param"] for d in sens["tsne_perplexity"]]
    ts_s = [d["silhouette"] for d in sens["tsne_perplexity"]]
    ts_t = [d["trustworthiness"] for d in sens["tsne_perplexity"]]
    ax2.plot(ts_p, ts_t, marker="o", linewidth=2.2, color=PAL["blue"], label="t-SNE Trustworthiness (perplexity)")
    ax2.plot(ts_p, ts_s, marker="o", linestyle="--", linewidth=2.0, color=PAL["blue"], alpha=0.65, label="t-SNE Silhouette (perplexity)")
    if sens["umap_n_neighbors"]:
        um_p = [d["param"] for d in sens["umap_n_neighbors"]]
        um_s = [d["silhouette"] for d in sens["umap_n_neighbors"]]
        um_t = [d["trustworthiness"] for d in sens["umap_n_neighbors"]]
        ax2.plot(um_p, um_t, marker="s", linewidth=2.2, color=PAL["purple"], label="UMAP Trustworthiness (n_neighbors)")
        ax2.plot(um_p, um_s, marker="s", linestyle="--", linewidth=2.0, color=PAL["purple"], alpha=0.65, label="UMAP Silhouette (n_neighbors)")
    ax2.set_xticks([5, 15, 30, 50])
    ax2.set_ylim(0.35, 1.03)
    ax2.set_xlabel("Taille de voisinage (perplexity pour t-SNE · n_neighbors pour UMAP)")
    ax2.set_ylabel("Score")
    ax2.set_title("Sensibilité aux hyperparamètres : compromis local vs global")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, linestyle="--", color=PAL["grid"])
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "metrics_and_hyperparams.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Deep Autoencoder convergence + 0-9 digit reconstructions (Original vs Autoencoder vs PCA)
    fig = plt.figure(figsize=(14.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.4], wspace=0.34)
    fig.suptitle("Deep Autoencoder (64 → 32 → 16 → 2 → 16 → 32 → 64) — Convergence & Reconstruction depuis 2D", fontsize=13.5, fontweight="bold", color=PAL["navy"], y=1.02)

    ax_loss = fig.add_subplot(gs[0, 0])
    ep = np.arange(1, len(ae.train_losses_) + 1)
    ax_loss.plot(ep, ae.train_losses_, color=PAL["blue"], linewidth=2.2, label=f"Train MSE (final = {ae.train_losses_[-1]:.4f})")
    ax_loss.plot(ep, ae.val_losses_, color=PAL["amber"], linewidth=2.2, linestyle="--", label=f"Validation MSE (final = {ae.val_losses_[-1]:.4f})")
    ax_loss.axhline(methods["PCA"]["reconstruction_mse"], color=PAL["red"], linestyle=":", linewidth=1.8, label=f"Baseline PCA 2D MSE ({methods['PCA']['reconstruction_mse']:.4f})")
    ax_loss.set_title("Courbe d'apprentissage (Adam, 160 époques)")
    ax_loss.set_xlabel("Époque")
    ax_loss.set_ylabel("Erreur quadratique moyenne (MSE)")
    ax_loss.legend(frameon=False, fontsize=8.8)
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)
    ax_loss.grid(True, linestyle="--", color=PAL["grid"])
    ax_loss.set_axisbelow(True)

    # Right: 3 rows x 10 cols (Original, Autoencoder 2D recon, PCA 2D recon)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42).fit(X)
    X_pca_rec = np.clip(pca.inverse_transform(pca.transform(X)), 0, 1)
    X_ae_rec = ae.reconstruct(X)

    sub_gs = gs[0, 1].subgridspec(3, 10, hspace=0.12, wspace=0.08)
    row_titles = ["Original (64D)", "Autoencoder (2D)", "PCA (2D)"]
    row_data = [X, X_ae_rec, X_pca_rec]
    # Pick first occurrence of each digit 0..9
    digit_idxs = [int(np.where(y == d)[0][0]) for d in range(10)]
    for r_i, (r_lbl, arr) in enumerate(zip(row_titles, row_data)):
        for c_i, idx in enumerate(digit_idxs):
            ax_img = fig.add_subplot(sub_gs[r_i, c_i])
            ax_img.imshow(arr[idx].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            if r_i == 0:
                ax_img.set_title(str(c_i), fontsize=9, fontweight="bold", color=PAL["navy"])
            if c_i == 0:
                ax_img.set_ylabel(r_lbl, fontsize=8.5, fontweight="bold", color=PAL["navy"], rotation=0, labelpad=52, va="center")

    fig.savefig(IMG_DIR / "autoencoder_reconstruction.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Remove superseded old chart if present
    old_img = IMG_DIR / "pca_tsne_umap_comparison.png"
    if old_img.exists():
        old_img.unlink()

    summary = {"dataset": res["dataset"], "methods": methods, "sensitivity": sens}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    generate_all()
