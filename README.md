# Réduction de dimension sur MNIST Digits : PCA vs t-SNE vs UMAP

<!-- PORTFOLIO-HIGHLIGHTS:START -->
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/PCA%20%7C%20t--SNE-scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![UMAP](https://img.shields.io/badge/UMAP-Manifold%20Learning-7C3AED)

## Chiffres clés & Benchmark quantitatif (`load_digits`, 1 797 × 64)

| Algorithme | Score de Silhouette (2D) | Temps d'exécution | Interprétation |
|---|---|---|---|
| **PCA** *(linéaire)* | **0,105** | **0,01 s** | Ultra-rapide mais fort chevauchement entre classes non linéaires |
| **t-SNE** *(perplexity = 30)* | **0,555** | **7,59 s** | Très bonne séparation locale des 10 chiffres (×5,3 vs PCA) |
| **UMAP** *(n_neighbors = 15)* | **0,625** *(meilleur)* | **34,65 s** *(1ᵉʳ run JIT)* | Clusters les plus compacts et mieux séparés globalement (**+12,6 %** vs t-SNE) |

## Aperçu visuel (Projections 2D comparées)

![Comparaison 2D PCA vs t-SNE vs UMAP sur MNIST Digits](images/pca_tsne_umap_comparison.png)

> **Ce que ce graphique prouve :** Sur des images haute dimension (64 pixels), la projection linéaire **PCA** écrase et mélange les classes (`Silhouette = 0,105`), alors que les méthodes non linéaires révèlent la structure réelle en 10 îlots distincts. **Conclusion :** **UMAP** obtient la meilleure séparation globale (`Silhouette = 0,625`, **+12,6 %** devant t-SNE `0,555` et **×6** devant PCA), justifiant son choix pour l'exploration visuelle et le clustering de données complexes.
<!-- PORTFOLIO-HIGHLIGHTS:END -->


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
