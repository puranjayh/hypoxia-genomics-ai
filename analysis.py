"""
Hypoxia vs Normoxia Gene Expression Analysis
---------------------------------------------
Pipeline:
  1. Load RNA-seq count data from GEO GSE260794
  2. Preprocessing: log2 transform, variance filter, standardize
  3. PCA visualization
  4. Differential expression: t-tests + volcano plot
  5. Random Forest classification (samples as observations)

Data: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE260794
Supervised by Dr. Sarita Poonia (PhD, Cleveland Clinic) at Pharmint, Singapore
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

FILENAME = "GSE260794_shZHX2-raw-count.txt.gz"

df = pd.read_csv(FILENAME, sep="\t", index_col=0)

# Keep only control samples (drop shZHX2 knockdown columns)
df = df.drop(columns=['H.shZHX2_1', 'H.shZHX2_2', 'H.shZHX2_3'])

print(f"Loaded: {df.shape[0]:,} genes x {df.shape[1]} samples")
print(f"Samples: {df.columns.tolist()}")

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

# Log2(x + 1) transformation — stabilizes variance across expression range
log_df = np.log2(df + 1)

# Remove low-variance genes — not informative for classification
filtered_df = log_df.loc[log_df.var(axis=1) > 0.5]
print(f"After variance filter: {filtered_df.shape[0]:,} genes retained")

# Transpose: samples as rows, genes as columns
transposed_df = filtered_df.T

# StandardScaler: mean=0, std=1 per gene
scaler = StandardScaler()
scaled_array = scaler.fit_transform(transposed_df)
scaled_df = pd.DataFrame(scaled_array, index=transposed_df.index, columns=transposed_df.columns)

print(f"Scaled data shape: {scaled_df.shape}")

# ─────────────────────────────────────────────
# 3. PCA VISUALIZATION
# ─────────────────────────────────────────────

pca = PCA(n_components=2)
pca_result = pca.fit_transform(scaled_df)

pca_df = pd.DataFrame(pca_result, columns=['PC1', 'PC2'], index=scaled_df.index)
pca_df['Condition'] = ['Normoxia'] * 3 + ['Hypoxia'] * 3

plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=pca_df,
    x='PC1', y='PC2',
    hue='Condition',
    palette={'Normoxia': '#1f77b4', 'Hypoxia': '#d62728'},
    s=120,
    edgecolor='black'
)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.title("PCA: Hypoxia vs Normoxia Gene Expression")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("plots/pca.png", dpi=150)
plt.show()
print("PCA saved to plots/pca.png")

# ─────────────────────────────────────────────
# 4. DIFFERENTIAL EXPRESSION + VOLCANO PLOT
# ─────────────────────────────────────────────

# Use original transposed (pre-scaling) for fold change calculation
genes_df = filtered_df  # genes as rows, samples as columns

normoxia_cols = ['N.shCtrl_1', 'N.shCtrl_2', 'N.shCtrl_3']
hypoxia_cols  = ['H.shCtrl_1', 'H.shCtrl_2', 'H.shCtrl_3']

mean_normoxia = genes_df[normoxia_cols].mean(axis=1)
mean_hypoxia  = genes_df[hypoxia_cols].mean(axis=1)
log2_fc = mean_hypoxia - mean_normoxia  # log-space subtraction = fold change

# t-test per gene
p_values = []
for gene in genes_df.index:
    _, pval = ttest_ind(
        genes_df.loc[gene, hypoxia_cols],
        genes_df.loc[gene, normoxia_cols],
        equal_var=False
    )
    p_values.append(pval)

p_values = np.array(p_values)

volcano_df = pd.DataFrame({
    'log2FC': log2_fc,
    'neg_log10_p': -np.log10(p_values + 1e-300),  # avoid log(0)
    'gene': genes_df.index
})

# Significance thresholds
FC_THRESH = 1.0
P_THRESH  = 0.05

volcano_df['significant'] = (
    (abs(volcano_df['log2FC']) >= FC_THRESH) &
    (p_values < P_THRESH)
)

# Clip y-axis for visual clarity
volcano_df['neg_log10_p'] = volcano_df['neg_log10_p'].clip(upper=7)

# Most up/downregulated genes
most_up   = volcano_df.loc[volcano_df['log2FC'].idxmax()]
most_down = volcano_df.loc[volcano_df['log2FC'].idxmin()]

print(f"\nMost upregulated:   {most_up['gene']}  (log2FC = {most_up['log2FC']:.3f})")
print(f"Most downregulated: {most_down['gene']} (log2FC = {most_down['log2FC']:.3f})")

plt.figure(figsize=(10, 7))
colors = volcano_df['significant'].map({True: 'red', False: 'lightgrey'})
plt.scatter(
    volcano_df['log2FC'],
    volcano_df['neg_log10_p'],
    c=colors, alpha=0.7, edgecolors='none', s=10
)

# Threshold lines
plt.axhline(-np.log10(P_THRESH), linestyle='--', color='blue',  linewidth=1, label='p = 0.05')
plt.axvline( FC_THRESH,          linestyle='--', color='green', linewidth=1, label='|log2FC| = 1')
plt.axvline(-FC_THRESH,          linestyle='--', color='green', linewidth=1)

# Annotate top genes
plt.scatter(most_up['log2FC'],   most_up['neg_log10_p'],   color='blue',  s=60, zorder=5, label='Most Upregulated')
plt.scatter(most_down['log2FC'], most_down['neg_log10_p'], color='green', s=60, zorder=5, label='Most Downregulated')
plt.text(most_up['log2FC'],   most_up['neg_log10_p']   + 0.2, most_up['gene'],   fontsize=8, ha='center')
plt.text(most_down['log2FC'], most_down['neg_log10_p'] + 0.2, most_down['gene'], fontsize=8, ha='center')

plt.xlabel('Log2 Fold Change (Hypoxia vs Normoxia)')
plt.ylabel('-log10(p-value)')
plt.title('Volcano Plot: Differential Gene Expression')
plt.legend(fontsize=8)
plt.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig("plots/volcano.png", dpi=150)
plt.show()
print("Volcano plot saved to plots/volcano.png")

# ─────────────────────────────────────────────
# 5. RANDOM FOREST CLASSIFICATION
# ─────────────────────────────────────────────
#
# Correct approach: classify SAMPLES (6 rows) using all genes as features.
# Previous version used long-format data (thousands of single expression values)
# which is statistically incorrect — each sample should be one observation.
#
# With only 6 samples, standard train/test split is unreliable.
# Leave-One-Out Cross Validation (LOO-CV) is the correct method:
# train on 5 samples, test on 1, repeat 6 times.
# ─────────────────────────────────────────────

X = scaled_df.values                     # shape: (6 samples, N genes)
y = np.array([0, 0, 0, 1, 1, 1])        # 0 = Normoxia, 1 = Hypoxia

loo = LeaveOneOut()
y_true, y_pred = [], []

for train_idx, test_idx in loo.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred.append(clf.predict(X_test)[0])
    y_true.append(y_test[0])

print("\n── Random Forest (Leave-One-Out CV) ──")
print(f"Accuracy: {accuracy_score(y_true, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['Normoxia', 'Hypoxia']))

# Confusion matrix
plt.figure(figsize=(4, 3))
sns.heatmap(
    confusion_matrix(y_true, y_pred),
    annot=True, fmt='d', cmap='Blues',
    xticklabels=['Normoxia', 'Hypoxia'],
    yticklabels=['Normoxia', 'Hypoxia']
)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (LOO-CV)")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved to plots/confusion_matrix.png")
