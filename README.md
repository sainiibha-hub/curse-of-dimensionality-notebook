# High-Dimensional Data: Understanding, Handling, and a Worked Use Case

A hands-on notebook exploring the **Curse of Dimensionality** — why adding more (irrelevant) columns to a dataset can actively *hurt* a machine learning model, and how to fix it.

## 📌 What's inside

- **Live demo** of distance concentration as dimensions increase (2 → 10,000)
- **Real experiment**: KNN accuracy on the `digits` dataset drop from **97% → 30%** as useless noise columns are added (0 → 3000)
- **Fix #1 — PCA**: recovers most of the lost accuracy by compressing noisy columns into information-rich components
- **Fix #2 — t-SNE**: visualizing 64-dimensional data in 2D
- **Fix #3 — Feature Selection (Filter method)**: `VarianceThreshold`
- **Fix #4 — Feature Selection (Embedded method)**: `LassoCV` on a synthetic "large p, small n" dataset (500 columns, only 15 informative)
- **Full pipeline**: Scale → PCA → SVC, tuned automatically with `GridSearchCV` (final test accuracy: **98.3%**)

## 🧠 Key takeaway

More columns isn't automatically better — irrelevant/noisy dimensions can actively damage a distance-based model's performance. Dimensionality reduction (PCA) and feature selection (VarianceThreshold, LASSO) are essential tools once your dataset grows wide.

## 🛠️ Tech stack

- Python
- scikit-learn (`sklearn.datasets`, `PCA`, `TSNE`, `KNeighborsClassifier`, `LassoCV`, `SVC`, `Pipeline`, `GridSearchCV`)
- NumPy, Pandas
- Matplotlib

## ▶️ How to run

1. Clone the repo
   ```bash
   git clone https://github.com/sainiibha-hub/<repo-name>.git
   cd <repo-name>
   ```
2. Install dependencies
   ```bash
   pip install numpy pandas matplotlib scikit-learn jupyter (can use Anaconda )
   ```
3. Launch the notebook
   ```bash
   jupyter notebook High_Dimensional_Data_Notebook.ipynb
   ```
4. Run all cells top to bottom.

## 📊 Results snapshot

| Noise columns added | Total columns | KNN accuracy (raw) | KNN accuracy (PCA-reduced) |
|---|---|---|---|
| 0 | 64 | 0.970 | 0.970 |
| 100 | 164 | 0.896 | 0.867 |
| 500 | 564 | 0.659 | 0.652 |
| 1000 | 1064 | 0.459 | 0.457 |
| 3000 | 3064 | 0.300 | 0.296 |

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 🙋 Author

**Ibha Saini**
[GitHub](https://github.com/sainiibha-hub) · [LinkedIn](https://linkedin.com/in/ibha04-saini)
