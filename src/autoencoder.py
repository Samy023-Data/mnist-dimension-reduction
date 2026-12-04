"""Deep Autoencoder symétrique (64 -> 32 -> 16 -> 2 -> 16 -> 32 -> 64) pour MNIST Digits.

Implémentation propre en NumPy pur (rétropropagation complète + optimiseur Adam +
initialisation He/Xavier), garantissant une exécution reproductible et rapide sans
dépendance GPU lourde, tout en offrant un espace latent 2D projetable hors-échantillon
(`encode`) et une reconstruction d'images (`reconstruct`).
"""

from __future__ import annotations

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float64)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class DeepAutoencoder:
    """Autoencoder profond à goulot d'étranglement 2D entraîné par Adam (MSE)."""

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dims: tuple[int, ...] = (32, 16),
        latent_dim: int = 2,
        lr: float = 0.008,
        epochs: int = 160,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        dims = [input_dim, *hidden_dims, latent_dim, *reversed(hidden_dims), input_dim]
        self.dims = dims
        self.bottleneck_idx = len(hidden_dims)  # layer index producing latent_dim
        self.n_layers = len(dims) - 1

        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i in range(self.n_layers):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = np.sqrt(2.0 / fan_in) if i not in (self.bottleneck_idx, self.n_layers - 1) else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

        self.train_losses_: list[float] = []
        self.val_losses_: list[float] = []

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_acts = []
        h = X
        for i in range(self.n_layers):
            z = h @ self.weights[i] + self.biases[i]
            pre_acts.append(z)
            if i == self.bottleneck_idx:
                h = z  # Goulot linéaire pour préserver la géométrie 2D
            elif i == self.n_layers - 1:
                h = _sigmoid(z)  # Pixels normalisés dans [0, 1]
            else:
                h = _relu(z)
            activations.append(h)
        return activations, pre_acts

    def fit(self, X_train: np.ndarray, X_val: np.ndarray | None = None) -> "DeepAutoencoder":
        rng = np.random.default_rng(self.seed)
        n = X_train.shape[0]

        # États Adam
        mW = [np.zeros_like(w) for w in self.weights]
        vW = [np.zeros_like(w) for w in self.weights]
        mb = [np.zeros_like(b) for b in self.biases]
        vb = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        self.train_losses_ = []
        self.val_losses_ = []

        for _ in range(self.epochs):
            perm = rng.permutation(n)
            X_shuf = X_train[perm]

            for start in range(0, n, self.batch_size):
                xb = X_shuf[start : start + self.batch_size]
                bs = xb.shape[0]
                acts, zs = self._forward(xb)
                x_hat = acts[-1]

                # Gradient MSE sur couche de sortie Sigmoid
                delta = (2.0 / (bs * self.input_dim)) * (x_hat - xb) * (x_hat * (1.0 - x_hat))

                gW = [None] * self.n_layers
                gb = [None] * self.n_layers
                for i in reversed(range(self.n_layers)):
                    gW[i] = acts[i].T @ delta
                    gb[i] = np.sum(delta, axis=0, keepdims=True)
                    if i > 0:
                        delta = delta @ self.weights[i].T
                        if (i - 1) != self.bottleneck_idx:
                            delta = delta * _relu_grad(zs[i - 1])

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for i in range(self.n_layers):
                    mW[i] = beta1 * mW[i] + (1.0 - beta1) * gW[i]
                    vW[i] = beta2 * vW[i] + (1.0 - beta2) * (gW[i] ** 2)
                    mb[i] = beta1 * mb[i] + (1.0 - beta1) * gb[i]
                    vb[i] = beta2 * vb[i] + (1.0 - beta2) * (gb[i] ** 2)

                    self.weights[i] -= self.lr * (mW[i] / bc1) / (np.sqrt(vW[i] / bc2) + eps)
                    self.biases[i] -= self.lr * (mb[i] / bc1) / (np.sqrt(vb[i] / bc2) + eps)

            train_mse = float(np.mean((self.reconstruct(X_train) - X_train) ** 2))
            self.train_losses_.append(train_mse)
            if X_val is not None:
                val_mse = float(np.mean((self.reconstruct(X_val) - X_val) ** 2))
                self.val_losses_.append(val_mse)

        return self

    def encode(self, X: np.ndarray) -> np.ndarray:
        h = X
        for i in range(self.bottleneck_idx + 1):
            z = h @ self.weights[i] + self.biases[i]
            h = z if i == self.bottleneck_idx else _relu(z)
        return h

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        acts, _ = self._forward(X)
        return acts[-1]

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.encode(X)
