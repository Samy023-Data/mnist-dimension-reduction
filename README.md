# Réduction de dimension sur MNIST Digits : PCA vs t-SNE vs UMAP

Comparaison en Python de trois algorithmes de réduction de dimension (**PCA**, **t-SNE**, **UMAP**) sur le jeu public `sklearn.datasets.load_digits` (1 797 images 8×8 de chiffres manuscrits), évalués qualitativement (visualisation 2D) et quantitativement (temps de calcul et **score de Silhouette** dans l'espace projeté).

## Structure du dépôt

```text
mnist-dimension-reduction/
├── dimension_reduction_digits.ipynb   # Notebook Colab-ready (0 erreur)
├── requirements.txt
├── .gitignore
└── README.md
```

## Exécution

```bash
pip install -r requirements.txt
jupyter notebook dimension_reduction_digits.ipynb
```
