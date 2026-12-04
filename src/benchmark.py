"""Benchmark scientifique multi-métriques : PCA vs t-SNE vs UMAP vs Deep Autoencoder.

Évalue chaque méthode sur le jeu MNIST Digits (`load_digits`, 1 797 × 64) selon 6 axes :
  1. Silhouette Score (séparation visuelle des clusters dans l'espace 2D)
  2. Trustworthiness (fidélité des voisinages locaux 64D -> 2D)
  3. Downstream k-NN Accuracy (validation croisée 5-fold en 2D)
  4. Downstream K-Means ARI (Adjusted Rand Index : clustering non supervisé en 2D)
  5. Capacité de projection hors-échantillon (`transform()` sur nouvelles données)
  6. Temps d'exécution (s) & erreur de reconstruction MSE (PCA & Autoencoder)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

from src.autoencoder import DeepAutoencoder

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")


def evaluate_embedding(X_orig: np.ndarray, X_2d: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    """Calcule les 4 métriques quantitatives de qualité d'une projection 2D."""
    sil = float(silhouette_score(X_2d, y))
    trust = float(trustworthiness(X_orig, X_2d, n_neighbors=12))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    knn_acc = float(cross_val_score(KNeighborsClassifier(n_neighbors=5), X_2d, y, cv=cv, scoring="accuracy").mean())

    km_labels = KMeans(n_clusters=10, n_init=10, random_state=seed).fit_predict(X_2d)
    ari = float(adjusted_rand_score(y, km_labels))

    return {
        "silhouette": round(sil, 4),
        "trustworthiness": round(trust, 4),
        "knn_cv_accuracy": round(knn_acc, 4),
        "kmeans_ari": round(ari, 4),
    }


def run_full_benchmark(
    ae_epochs: int = 160,
    include_umap: bool = True,
    seed: int = 42,
) -> dict:
    """Exécute le benchmark complet des 4 méthodes + l'étude de sensibilité."""
    digits = load_digits()
    X_raw = digits.data.astype(np.float64)
    y = digits.target
    X = X_raw / 16.0  # Normalisation exacte dans [0, 1]

    X_train, X_val, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    results: dict[str, dict] = {}
    embeddings: dict[str, np.ndarray] = {}

    # 1. PCA (linéaire)
    t0 = time.perf_counter()
    pca = PCA(n_components=2, random_state=seed)
    X_pca = pca.fit_transform(X)
    t_pca = time.perf_counter() - t0
    pca_recon_mse = float(np.mean((pca.inverse_transform(X_pca) - X) ** 2))
    results["PCA"] = {
        **evaluate_embedding(X, X_pca, y, seed=seed),
        "time_s": round(t_pca, 3),
        "out_of_sample_transform": True,
        "reconstruction_mse": round(pca_recon_mse, 5),
        "explained_variance_2d_pct": round(float(pca.explained_variance_ratio_.sum() * 100), 2),
    }
    embeddings["PCA"] = X_pca

    # 2. Deep Autoencoder (réseau de neurones profond 64->32->16->2->16->32->64)
    t0 = time.perf_counter()
    ae = DeepAutoencoder(input_dim=64, hidden_dims=(32, 16), latent_dim=2, lr=0.008, epochs=ae_epochs, batch_size=64, seed=seed)
    ae.fit(X_train, X_val=X_val)
    X_ae = ae.encode(X)
    t_ae = time.perf_counter() - t0
    ae_recon = ae.reconstruct(X)
    ae_recon_mse = float(np.mean((ae_recon - X) ** 2))
    results["Deep Autoencoder"] = {
        **evaluate_embedding(X, X_ae, y, seed=seed),
        "time_s": round(t_ae, 3),
        "out_of_sample_transform": True,
        "reconstruction_mse": round(ae_recon_mse, 5),
        "val_mse_final": round(float(ae.val_losses_[-1]), 5),
    }
    embeddings["Deep Autoencoder"] = X_ae

    # 3. t-SNE (Manifold non linéaire)
    t0 = time.perf_counter()
    X_tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(X)
    t_tsne = time.perf_counter() - t0
    results["t-SNE"] = {
        **evaluate_embedding(X, X_tsne, y, seed=seed),
        "time_s": round(t_tsne, 3),
        "out_of_sample_transform": False,
        "reconstruction_mse": None,
    }
    embeddings["t-SNE"] = X_tsne

    # 4. UMAP (Manifold topologique)
    if include_umap:
        try:
            import umap

            t0 = time.perf_counter()
            X_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=seed, n_jobs=1).fit_transform(X)
            t_umap = time.perf_counter() - t0
            results["UMAP"] = {
                **evaluate_embedding(X, X_umap, y, seed=seed),
                "time_s": round(t_umap, 3),
                "out_of_sample_transform": True,
                "reconstruction_mse": None,
            }
            embeddings["UMAP"] = X_umap
        except ImportError:
            pass

    # 5. Sensibilité aux hyperparamètres (t-SNE perplexity & UMAP n_neighbors)
    sensitivity: dict[str, list[dict]] = {"tsne_perplexity": [], "umap_n_neighbors": []}
    for perp in (5, 15, 30, 50):
        emb_p = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed).fit_transform(X)
        m_p = evaluate_embedding(X, emb_p, y, seed=seed)
        sensitivity["tsne_perplexity"].append({"param": perp, **m_p})

    if include_umap and "UMAP" in results:
        import umap

        for nn in (5, 15, 30, 50):
            emb_u = umap.UMAP(n_components=2, n_neighbors=nn, min_dist=0.1, random_state=seed, n_jobs=1).fit_transform(X)
            m_u = evaluate_embedding(X, emb_u, y, seed=seed)
            sensitivity["umap_n_neighbors"].append({"param": nn, **m_u})

    return {
        "dataset": {"name": "sklearn.datasets.load_digits", "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "n_classes": 10},
        "methods": results,
        "sensitivity": sensitivity,
        "embeddings": embeddings,
        "y": y,
        "X_norm": X,
        "ae_model": ae,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PCA vs Deep Autoencoder vs t-SNE vs UMAP sur MNIST Digits.")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--no-umap", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_full_benchmark(ae_epochs=args.epochs, include_umap=not args.no_umap)
    print("=== BENCHMARK RÉDUCTION DE DIMENSION (MNIST Digits, n=1 797 × 64) ===")
    print(f"{'Méthode':<18} {'Trust.':>8} {'k-NN Acc':>9} {'ARI':>7} {'Silh.':>7} {'Temps':>8} {'MSE':>9}")
    print("-" * 74)
    for name, m in res["methods"].items():
        mse_s = f"{m['reconstruction_mse']:.4f}" if m["reconstruction_mse"] is not None else "—"
        print(
            f"{name:<18} {m['trustworthiness']:>8.4f} {m['knn_cv_accuracy']*100:>8.2f}% "
            f"{m['kmeans_ari']:>7.4f} {m['silhouette']:>7.4f} {m['time_s']:>7.2f}s {mse_s:>9}"
        )

    if args.out_json:
        serializable = {
            "dataset": res["dataset"],
            "methods": res["methods"],
            "sensitivity": res["sensitivity"],
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
