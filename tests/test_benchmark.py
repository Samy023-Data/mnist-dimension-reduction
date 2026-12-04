import unittest
import numpy as np

from src.autoencoder import DeepAutoencoder
from src.benchmark import evaluate_embedding, run_full_benchmark


class TestMnistDimensionReduction(unittest.TestCase):
    def test_deep_autoencoder_converges_and_reconstructs(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.uniform(0.0, 1.0, size=(120, 64))
        ae = DeepAutoencoder(input_dim=64, hidden_dims=(16,), latent_dim=2, lr=0.02, epochs=25, batch_size=32, seed=42)
        ae.fit(X[:100], X_val=X[100:])
        self.assertEqual(ae.encode(X[:10]).shape, (10, 2))
        self.assertEqual(ae.reconstruct(X[:10]).shape, (10, 64))
        self.assertLess(ae.train_losses_[-1], ae.train_losses_[0])

    def test_benchmark_metrics_without_umap_fast(self) -> None:
        res = run_full_benchmark(ae_epochs=60, include_umap=False, seed=42)
        methods = res["methods"]
        self.assertIn("PCA", methods)
        self.assertIn("Deep Autoencoder", methods)
        self.assertIn("t-SNE", methods)

        # Le Deep Autoencoder et t-SNE doivent nettement dépasser la PCA linéaire en Trustworthiness et k-NN
        self.assertGreater(methods["Deep Autoencoder"]["trustworthiness"], methods["PCA"]["trustworthiness"])
        self.assertGreater(methods["t-SNE"]["knn_cv_accuracy"], 0.95)
        self.assertLess(methods["Deep Autoencoder"]["reconstruction_mse"], methods["PCA"]["reconstruction_mse"])

    def test_evaluate_embedding_bounds(self) -> None:
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(i * 4.0, 0.4, size=(20, 10)) for i in range(10)])
        y = np.repeat(np.arange(10), 20)
        m = evaluate_embedding(X, X[:, :2], y, seed=0)
        self.assertGreater(m["trustworthiness"], 0.8)
        self.assertGreater(m["knn_cv_accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
