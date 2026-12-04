# Benchmark Scientifique de Réduction de Dimension : PCA vs Deep Autoencoder vs t-SNE vs UMAP

[![CI](https://github.com/Samy023-Data/mnist-dimension-reduction/actions/workflows/ci.yml/badge.svg)](https://github.com/Samy023-Data/mnist-dimension-reduction/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![Deep Learning](https://img.shields.io/badge/Deep%20Autoencoder-NumPy%20Adam-7C3AED) ![scikit-learn](https://img.shields.io/badge/PCA%20%7C%20t--SNE-scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![UMAP](https://img.shields.io/badge/UMAP-Manifold%20Learning-0D9488)

---

## 1. Problématique & Objectif du projet

### La question scientifique et pratique
> **Lorsqu'on compresse des images haute dimension (64 pixels → 2 dimensions), quelle méthode de réduction de dimension choisir selon l'objectif visé : vitesse, reconstruction d'images, séparation visuelle, clustering non supervisé ou projection de nouvelles données en production ?**

Comparer ces méthodes uniquement « à l'œil » ou via un seul score de Silhouette est trompeur : une méthode peut produire de jolis clusters visuels (`t-SNE`) mais être incapable de projeter une nouvelle donnée (`transform()` impossible) ou de reconstruire l'image d'origine.

### Objectif du projet
Construire un **benchmark reproductible et multi-critères** sur `sklearn.datasets.load_digits` (**1 797 images 8×8**, 10 classes) comparant **3 grandes familles d'algorithmes** :
1. **Projection linéaire** : **PCA** (*Principal Component Analysis*).
2. **Deep Learning (réseau de neurones profond)** : **Deep Autoencoder** symétrique (`64 → 32 → 16 → 2 → 16 → 32 → 64`, rétropropagation complète & optimiseur **Adam** implémentés dans `src/autoencoder.py`).
3. **Manifold Learning non linéaire** : **t-SNE** et **UMAP**, complétés par une étude de **sensibilité aux hyperparamètres** (`perplexity` et `n_neighbors`).

---

## 2. Chiffres clés & Benchmark quantitatif (6 critères)

| Méthode | Famille | Trustworthiness *(local)* | k-NN Acc. aval *(CV 5-fold)* | K-Means ARI *(clustering)* | Silhouette *(2D)* | MSE Reconstruction | Projection hors-échantillon | Temps |
|---|---|---:|---:|---:|---:|---:|:---:|---:|
| **PCA** | Linéaire | 0,830 | 63,2 % | 0,388 | 0,105 | 0,0524 | Oui | **0,002 s** |
| **Deep Autoencoder** | **Deep Learning** | **0,961** | **90,1 %** | 0,507 | 0,221 | **0,0275 (−47,6 %)** | **Oui** | 2,27 s |
| **t-SNE** *(perplexity=30)* | Manifold non linéaire | **0,992** | 98,9 % | **0,889** | 0,555 | — | **Non** | 3,73 s |
| **UMAP** *(n_neighbors=15)* | Manifold topologique | 0,987 | **98,9 %** | 0,813 *(0,898 à n=30)* | **0,625** | — | **Oui** | 17,59 s *(1ᵉʳ run JIT)* |

---

## 3. Aperçus visuels

![Projections 2D comparées : PCA vs Deep Autoencoder vs t-SNE vs UMAP](images/benchmark_4_methods_2d.png)

> Sur 64 dimensions d'images, la **PCA** linéaire ne capte que **28,5 %** de variance sur 2 axes et mélange les chiffres (`k-NN = 63,2 %`), tandis que le **Deep Autoencoder** fait bondir la séparabilité à **90,1 %** et que **t-SNE / UMAP** atteignent **98,9 %** avec 10 îlots quasi parfaits. **Conclusion :** La structure des images de chiffres est fondamentalement non linéaire ; la PCA seule ne suffit pas pour l'exploration visuelle ou le clustering.

<br/>

![Benchmark multi-métriques et sensibilité aux hyperparamètres](images/metrics_and_hyperparams.png)

> L'évaluation croisée sur 4 métriques scientifiques confirme la complémentarité des approches, tandis que le balayage des hyperparamètres montre que **t-SNE** se dégrade nettement à faible perplexité (`perplexity = 5` → Silhouette chute à `0,431`) alors qu'**UMAP** reste très stable de `n_neighbors = 5` à `50` (Silhouette ~`0,623–0,630`). **Conclusion :** Pour une exploration robuste peu sensible au réglage fin, **UMAP (`n_neighbors = 15–30`)** offre le meilleur compromis global.

<br/>

![Convergence du Deep Autoencoder et reconstruction d'images depuis l'espace latent 2D](images/autoencoder_reconstruction.png)

> Contrairement à t-SNE et UMAP, le **Deep Autoencoder** apprend une fonction paramétrique bidirectionnelle qui compresse chaque image 8×8 en **2 nombres réels** puis la reconstruit avec une MSE de **0,0275** (soit **−47,6 % d'erreur** par rapport à la reconstruction PCA 2D à `0,0524`), sans surapprentissage (courbes Train et Validation très proches). **Conclusion :** L'Autoencoder est la seule méthode capable à la fois de projeter de nouvelles images en production, d'atteindre 90 % de séparabilité en 2D et de reconstruire lisiblement les chiffres 0 à 9.

---

## 4. Matrice de décision : quelle méthode choisir en pratique ?

| Cas d'usage | Méthode recommandée | Pourquoi |
|---|---|---|
| **Pré-traitement ultra-rapide / réduction linéaire interprétable** | **PCA** | Instantanée (`0,002 s`), déterministe, axes orthogonaux explicables |
| **Compression paramétrique, débruitage ou détection d'anomalies par reconstruction** | **Deep Autoencoder** | Seule méthode non linéaire avec décodeur (`−47,6 %` MSE vs PCA) et `.encode()` hors-échantillon |
| **Visualisation exploratoire ponctuelle d'un jeu figé** | **t-SNE** (`perplexity = 15–30`) | Meilleure fidélité locale (`Trustworthiness = 0,992`) et meilleur clustering `K-Means ARI = 0,889` |
| **Clustering + pipeline ML devant projeter de nouvelles données** | **UMAP** (`n_neighbors = 15–30`) | Meilleur score de Silhouette (`0,625`), `98,9 %` k-NN, stable et supporte `.transform()` |

---

## 5. Structure du dépôt

```text
mnist-dimension-reduction/
├── src/
│   ├── __init__.py
│   ├── autoencoder.py                  # Deep Autoencoder (64->32->16->2->16->32->64, Adam, NumPy)
│   ├── benchmark.py                    # Benchmark 4 méthodes × 6 métriques + sensibilité hyperparamètres
│   └── generate_visuals.py             # Régénération reproductible des 3 figures scientifiques
├── tests/
│   └── test_benchmark.py               # Tests unitaires (convergence Autoencoder, hiérarchie métriques)
├── images/                             # 3 figures haute définition générées par src/generate_visuals.py
├── dimension_reduction_digits.ipynb    # Notebook exploratoire Colab-ready
├── .github/workflows/ci.yml            # CI GitHub Actions (Python 3.11 / 3.12)
├── Makefile
├── requirements.txt
└── README.md
```

---

## 6. Exécution rapide

```bash
pip install -r requirements.txt

# Lancer le benchmark complet en ligne de commande
python3 -m src.benchmark --epochs 160

# Régénérer les 3 visuels scientifiques dans images/
python3 -m src.generate_visuals

# Exécuter les tests unitaires
python3 -m unittest discover -s tests -v
```
