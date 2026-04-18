# ML Pipeline for Hypoxia vs Normoxia Gene Expression Classification

Differential gene expression analysis and machine learning classification of hypoxic vs normoxic cancer cell states from RNA-seq data — PCA, volcano plots, and Random Forest classifier across 60,000+ gene profiles.

## Background

Hypoxia (reduced oxygen availability) is a critical feature of the tumor microenvironment and a driving force in cancer progression. Under hypoxic stress, cancer cells undergo transcriptional reprogramming to promote survival, angiogenesis, and therapy resistance.

This project identifies genes that are differentially expressed between hypoxic and normoxic conditions using RNA-seq data from GEO accession **GSE260794**, then trains a machine learning classifier to distinguish between the two conditions.

Done under the supervision of **Dr. Sarita Poonia (PhD, Cleveland Clinic)** at **Pharmint, Singapore**.

---

## Key Findings

- **Most upregulated gene:** CA9 (Carbonic Anhydrase IX) — a well-established downstream target of HIF-1α and marker of tumor hypoxia
- **Most downregulated gene:** CYP26B1 (Cytochrome P450 Family 26 Subfamily B Member 1) — involved in retinoic acid metabolism and cell differentiation
- **Random Forest classifier accuracy:** 63% (balanced across both classes)
- **Significant pathways identified:** HIF-1 signaling, Glycolysis/Gluconeogenesis (Warburg effect), Retinoic acid signaling

---

## Pipeline

```
Raw RNA-seq counts (60,000+ genes)
        ↓
Log2(x+1) transformation
        ↓
Low-variance gene filtering (var > 0.5)
        ↓
StandardScaler normalization (mean=0, std=1)
        ↓
PCA (2 components) → cluster visualization
        ↓
t-tests per gene + log2 fold change → volcano plot
        ↓
Random Forest classifier (80/20 train/test split)
```

---

## Results

### PCA Plot
Hypoxia and Normoxia samples form distinct clusters, confirming strong biological signal over noise. PC1 and PC2 capture the major variance in the dataset.

### Volcano Plot
Genes plotted by log2 fold change (x-axis) vs statistical significance (y-axis). Red points exceed both thresholds (|log2FC| ≥ 1, p < 0.05). CA9 and CYP26B1 annotated as the most extreme up/downregulated genes.

### Classifier Performance
| Metric | Normoxia | Hypoxia |
|--------|----------|---------|
| Precision | 0.62 | 0.63 |
| Recall | 0.62 | 0.63 |
| F1-Score | 0.62 | 0.63 |
| **Overall Accuracy** | | **63%** |

Balanced performance across both classes with no severe bias. Moderate accuracy reflects overlapping expression patterns — future work could include feature selection and parameter tuning.

---

## Data

Dataset: [GEO GSE260794](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE260794)

- 3 Hypoxia samples (H.shCtrl_1, H.shCtrl_2, H.shCtrl_3)
- 3 Normoxia samples (N.shCtrl_1, N.shCtrl_2, N.shCtrl_3)

The original dataset contained 42 Normoxia vs 3 Hypoxia samples — a heavily imbalanced split that would bias the classifier. A balanced 3v3 subset was selected for analysis.

> Data not included in this repo. Download directly from GEO using the accession above.

---

## Tech Stack

- Python 3.10
- pandas, numpy
- scikit-learn (PCA, StandardScaler, RandomForestClassifier)
- scipy (ttest_ind)
- matplotlib, seaborn

---

## Files

```
├── analysis.py          # Full pipeline: preprocessing, PCA, volcano plot, classifier
├── plots/
│   ├── pca.png          # PCA cluster plot
│   └── volcano.png      # Volcano plot with annotated top genes
└── report.pdf           # Full research report with pathway analysis
```

---

## Acknowledgements

Pharmint Singapore, Dr. Sarita Poonia (PhD Fellow, Cleveland Clinic), Gene Expression Omnibus.