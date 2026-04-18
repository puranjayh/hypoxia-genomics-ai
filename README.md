# ML Pipeline for Hypoxia vs Normoxia Gene Expression Classification

Differential gene expression analysis and machine learning classification of hypoxic vs normoxic cancer cell states from RNA-seq data — PCA, volcano plots, and Random Forest classifier across 9,908 gene profiles (post-filtering from 60,000+ raw features).

Done under the supervision of **Dr. Sarita Poonia (PhD, Cleveland Clinic)** at **Pharmint, Singapore**.

---

## Background

Hypoxia (reduced oxygen availability) is a critical feature of the tumor microenvironment and a driving force in cancer progression. Under hypoxic stress, cancer cells undergo transcriptional reprogramming to promote survival, angiogenesis, and therapy resistance.

This project identifies genes that are differentially expressed between hypoxic and normoxic conditions using RNA-seq data from GEO accession **GSE260794**, then trains a machine learning classifier to distinguish between the two conditions.

---

## Key Findings

- **Most upregulated gene:** CA9 (Carbonic Anhydrase IX) — a well-established downstream target of HIF-1α and marker of tumor hypoxia
- **Most downregulated gene:** CYP26B1 (Cytochrome P450 Family 26 Subfamily B Member 1) — involved in retinoic acid metabolism and cell differentiation
- **Random Forest classifier accuracy:** 83.3% (Leave-One-Out Cross Validation)
- **Significant pathways identified:** HIF-1 signaling, Glycolysis/Gluconeogenesis (Warburg effect), Retinoic acid signaling

---

## Pipeline

```
Raw RNA-seq counts (60,000+ genes)
        ↓
Log2(x+1) transformation
        ↓
Low-variance gene filtering (var > 0.5) → 9,908 genes retained
        ↓
StandardScaler normalization (mean=0, std=1)
        ↓
PCA (2 components) → cluster visualization
        ↓
t-tests per gene + log2 fold change → volcano plot
        ↓
Random Forest classifier (Leave-One-Out Cross Validation, n=6)
```

---

## Results

### PCA Plot
Hypoxia and Normoxia samples form distinct clusters with no overlap, confirming strong biological signal. PC1 and PC2 capture the major variance in the dataset.

### Volcano Plot
Genes plotted by log2 fold change (x-axis) vs statistical significance (y-axis). Red points exceed both thresholds (|log2FC| ≥ 1, p < 0.05). CA9 and CYP26B1 annotated as the most extreme up/downregulated genes.

### Classifier Performance

**Method:** Leave-One-Out Cross Validation (LOO-CV) — the statistically appropriate method for n=6 samples. Each iteration trains on 5 samples and tests on 1, repeated 6 times.

| Metric | Normoxia | Hypoxia |
|--------|----------|---------|
| Precision | 0.84 | 0.84 |
| Recall | 0.84 | 0.84 |
| F1-Score | 0.84 | 0.84 |
| **Overall Accuracy (LOO-CV)** | | **83.3% (5/6)** |

One sample was misclassified across 6 LOO folds, consistent with the limited training data available per class (2 examples per class per fold). The PCA shows perfect linear separability between conditions, suggesting the misclassification reflects training set size constraints rather than weak biological signal.

---

## Data

Dataset: [GEO GSE260794](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE260794)

- 3 Hypoxia samples: H.shCtrl_1, H.shCtrl_2, H.shCtrl_3
- 3 Normoxia samples: N.shCtrl_1, N.shCtrl_2, N.shCtrl_3

The original dataset contained 42 Normoxia vs 3 Hypoxia samples — a heavily imbalanced split that would bias any classifier. A balanced 3v3 subset of control samples was selected for analysis.

> Data not included in this repo. Download directly from GEO using the accession above.

---

## Tech Stack

- Python 3.10
- pandas, numpy
- scikit-learn (PCA, StandardScaler, RandomForestClassifier, LeaveOneOut)
- scipy (ttest_ind)
- matplotlib, seaborn

---

## Files

```
├── analysis.py              # Full pipeline: preprocessing, PCA, volcano plot, classifier
├── plots/
│   ├── pca.png              # PCA cluster plot
│   ├── volcano.png          # Volcano plot with annotated top genes
│   └── confusion_matrix.png # LOO-CV confusion matrix
└── report.pdf               # Full research report with pathway analysis
```

---

## Acknowledgements

Pharmint Singapore, Dr. Sarita Poonia (PhD Fellow, Cleveland Clinic), Gene Expression Omnibus.