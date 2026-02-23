"""
Task-02: K-Means Clustering — Customer Segmentation
=====================================================
Groups retail customers based on purchase history using:
  - Annual Income
  - Spending Score (1-100)
  - Purchase Frequency
  - Average Order Value

Dataset modelled after: Kaggle Customer Segmentation Tutorial
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ══════════════════════════════════════════════════════════════════
# 1. GENERATE REALISTIC CUSTOMER DATA
# ══════════════════════════════════════════════════════════════════
print("=" * 62)
print("   CUSTOMER SEGMENTATION — K-MEANS CLUSTERING")
print("=" * 62)

N = 300

# Simulate 5 natural customer clusters
def make_cluster(n, income_mu, income_std, score_mu, score_std,
                 freq_mu, freq_std, aov_mu, aov_std):
    return np.column_stack([
        np.random.normal(income_mu,  income_std,  n).clip(10, 200),
        np.random.normal(score_mu,   score_std,   n).clip(1,  100),
        np.random.normal(freq_mu,    freq_std,    n).clip(1,   52),
        np.random.normal(aov_mu,     aov_std,     n).clip(5,  800),
    ])

data = np.vstack([
    make_cluster(60,  25, 8,  20, 8,  4,  2,  30,  10),   # Low income, low spenders
    make_cluster(60,  30, 7,  80, 8,  30, 6,  45,  15),   # Low income, high spenders
    make_cluster(60,  10, 5,  50, 9,  15, 4,  80,  20),   # Middle income, average
    make_cluster(60, 100, 15, 15, 7,  5,  2, 400,  80),   # High income, careful
    make_cluster(60, 110, 12, 82, 7,  40, 8, 350,  70),   # High income, big spenders
])

df = pd.DataFrame(data, columns=[
    "Annual_Income_k",
    "Spending_Score",
    "Purchase_Frequency",
    "Avg_Order_Value",
])
df.index.name = "CustomerID"

print(f"\n[1] Dataset Shape: {df.shape}")
print(df.describe().round(2).to_string())

# ══════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ══════════════════════════════════════════════════════════════════
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(df)

# ══════════════════════════════════════════════════════════════════
# 3. OPTIMAL K — ELBOW + SILHOUETTE
# ══════════════════════════════════════════════════════════════════
k_range   = range(2, 11)
inertias  = []
sil_scores = []

for k in k_range:
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

best_k = k_range.start + np.argmax(sil_scores)
print(f"\n[2] Optimal K = {best_k}  (Silhouette = {max(sil_scores):.4f})")

# ══════════════════════════════════════════════════════════════════
# 4. FINAL MODEL
# ══════════════════════════════════════════════════════════════════
kmeans = KMeans(n_clusters=best_k, n_init=30, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

sil_final = silhouette_score(X_scaled, df["Cluster"])
print(f"[3] Final Silhouette Score: {sil_final:.4f}")

# ══════════════════════════════════════════════════════════════════
# 5. CLUSTER PROFILES
# ══════════════════════════════════════════════════════════════════
profile = df.groupby("Cluster").agg(
    Count=("Annual_Income_k", "count"),
    Avg_Income=("Annual_Income_k", "mean"),
    Avg_Score=("Spending_Score", "mean"),
    Avg_Freq=("Purchase_Frequency", "mean"),
    Avg_AOV=("Avg_Order_Value", "mean"),
).round(1)

# Label clusters
LABELS = {
    profile["Avg_Income"].idxmin(): "Budget Shoppers",
}
sorted_by_income = profile["Avg_Income"].sort_values()
cluster_names = [
    "💸 Budget Shoppers",
    "🛍️ Frequent Bargain Hunters",
    "🏪 Mid-Market Regulars",
    "💎 Affluent Minimalists",
    "👑 Premium Big Spenders",
]
name_map = dict(zip(profile["Avg_Income"].sort_values().index, cluster_names))
df["Cluster_Name"] = df["Cluster"].map(name_map)
profile["Label"] = profile.index.map(name_map)

print("\n[4] Cluster Profiles:")
print(profile.to_string())

# ══════════════════════════════════════════════════════════════════
# 6. PCA FOR 2D VISUALISATION
# ══════════════════════════════════════════════════════════════════
pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
centers_pca = pca.transform(kmeans.cluster_centers_)

# ══════════════════════════════════════════════════════════════════
# 7. DASHBOARD
# ══════════════════════════════════════════════════════════════════
PALETTE  = ["#4f8ef7", "#f7a34f", "#4ff7a0", "#f74f8e", "#bf4ff7"]
BG       = "#1a1d27"
DARK     = "#0f1117"
TEXT     = "white"
SUBTEXT  = "#aaaacc"

def style_ax(ax, title):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333650")

fig = plt.figure(figsize=(20, 16), facecolor=DARK)
fig.suptitle("🛒  Customer Segmentation — K-Means Clustering",
             fontsize=22, fontweight="bold", color=TEXT, y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

# ── Plot 1: Elbow Curve ─────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(list(k_range), inertias, "o-", color=PALETTE[0], lw=2.5, ms=7)
ax1.axvline(best_k, color=PALETTE[3], lw=2, linestyle="--", label=f"Best K={best_k}")
ax1.set_xlabel("Number of Clusters (K)")
ax1.set_ylabel("Inertia (WCSS)")
ax1.legend(fontsize=8, facecolor=BG, labelcolor=TEXT)
style_ax(ax1, "Elbow Method")

# ── Plot 2: Silhouette Scores ───────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
colors_sil = [PALETTE[3] if k == best_k else PALETTE[0] for k in k_range]
ax2.bar(list(k_range), sil_scores, color=colors_sil, edgecolor=DARK, width=0.6)
ax2.set_xlabel("Number of Clusters (K)")
ax2.set_ylabel("Silhouette Score")
ax2.text(best_k, max(sil_scores) + 0.005, f"Best: {max(sil_scores):.3f}",
         ha="center", color=PALETTE[3], fontsize=9, fontweight="bold")
style_ax(ax2, "Silhouette Analysis")

# ── Plot 3: PCA Cluster View ────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
for i, (c_id, name) in enumerate(name_map.items()):
    mask = df["Cluster"] == c_id
    ax3.scatter(X_pca[mask, 0], X_pca[mask, 1],
                color=PALETTE[i], s=30, alpha=0.7, edgecolors="none",
                label=name.split(" ", 1)[1])
ax3.scatter(centers_pca[:, 0], centers_pca[:, 1],
            c="white", s=180, marker="*", zorder=5, edgecolors="black", lw=0.5)
ax3.set_xlabel("PCA Component 1")
ax3.set_ylabel("PCA Component 2")
ax3.legend(fontsize=7, facecolor=BG, labelcolor=TEXT, loc="upper right")
style_ax(ax3, "PCA — Cluster View")

# ── Plot 4: Income vs Spending Score ────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
for i, (c_id, name) in enumerate(name_map.items()):
    mask = df["Cluster"] == c_id
    ax4.scatter(df.loc[mask, "Annual_Income_k"],
                df.loc[mask, "Spending_Score"],
                color=PALETTE[i], s=30, alpha=0.7, edgecolors="none", label=name[:3])
# Centroids in original space
centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax4.scatter(centers_orig[:, 0], centers_orig[:, 1],
            c="white", s=160, marker="*", zorder=5, edgecolors="black", lw=0.5)
ax4.set_xlabel("Annual Income ($k)")
ax4.set_ylabel("Spending Score")
style_ax(ax4, "Income vs Spending Score")

# ── Plot 5: Frequency vs AOV ────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
for i, (c_id, name) in enumerate(name_map.items()):
    mask = df["Cluster"] == c_id
    ax5.scatter(df.loc[mask, "Purchase_Frequency"],
                df.loc[mask, "Avg_Order_Value"],
                color=PALETTE[i], s=30, alpha=0.7, edgecolors="none")
ax5.scatter(centers_orig[:, 2], centers_orig[:, 3],
            c="white", s=160, marker="*", zorder=5, edgecolors="black", lw=0.5)
ax5.set_xlabel("Purchase Frequency (per year)")
ax5.set_ylabel("Avg Order Value ($)")
style_ax(ax5, "Frequency vs Avg Order Value")

# ── Plot 6: Cluster Size ────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
counts = [profile.loc[c_id, "Count"] for c_id in name_map.keys()]
short_names = [n.split(" ", 1)[1] for n in name_map.values()]
wedges, texts, autotexts = ax6.pie(
    counts, labels=None, autopct="%1.1f%%",
    colors=PALETTE[:best_k], startangle=140,
    pctdistance=0.75, wedgeprops=dict(edgecolor=DARK, linewidth=2)
)
for at in autotexts:
    at.set_color(DARK); at.set_fontsize(9); at.set_fontweight("bold")
ax6.legend(wedges, short_names, loc="lower center", bbox_to_anchor=(0.5, -0.18),
           ncol=2, fontsize=7, facecolor=BG, labelcolor=TEXT)
ax6.set_facecolor(DARK)
ax6.set_title("Cluster Distribution", color=TEXT, fontsize=11, fontweight="bold", pad=8)

# ── Plot 7: Radar / Feature Means Bar ───────────────────────────
ax7 = fig.add_subplot(gs[2, :2])
features_plot = ["Avg_Income", "Avg_Score", "Avg_Freq", "Avg_AOV"]
feat_labels   = ["Income ($k)", "Spending\nScore", "Purchase\nFreq", "Avg Order\nValue ($)"]
x = np.arange(len(features_plot))
width = 0.17
for i, (c_id, name) in enumerate(name_map.items()):
    vals = profile.loc[c_id, features_plot].values
    # Normalise for display
    vals_norm = vals / np.array([200, 100, 52, 800]) * 100
    ax7.bar(x + i * width - width * best_k / 2,
            vals_norm, width, color=PALETTE[i],
            edgecolor=DARK, label=name.split(" ", 1)[1], alpha=0.9)
ax7.set_xticks(x)
ax7.set_xticklabels(feat_labels, color=TEXT, fontsize=9)
ax7.set_ylabel("Normalised Value (% of max)")
ax7.legend(fontsize=7.5, facecolor=BG, labelcolor=TEXT, ncol=best_k)
style_ax(ax7, "Cluster Feature Comparison (Normalised)")

# ── Plot 8: Metrics Card ─────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis("off")
ax8.set_facecolor(BG)
for spine in ax8.spines.values():
    spine.set_edgecolor("#333650")

metrics = [
    ("Algorithm",        "K-Means"),
    ("Optimal K",        str(best_k)),
    ("Silhouette Score", f"{sil_final:.4f}"),
    ("Total Customers",  f"{len(df):,}"),
    ("Features Used",    "4"),
    ("Scaler",           "StandardScaler"),
    ("PCA Variance",     f"{pca.explained_variance_ratio_.sum()*100:.1f}%"),
]
y_pos = 0.93
ax8.text(0.5, 1.02, "📊 Model Summary", ha="center", va="top",
         transform=ax8.transAxes, color=TEXT, fontsize=12, fontweight="bold")
for label, value in metrics:
    ax8.text(0.08, y_pos, label + ":", color=SUBTEXT, fontsize=10,
             transform=ax8.transAxes)
    ax8.text(0.65, y_pos, value, color=PALETTE[2], fontsize=10,
             transform=ax8.transAxes, fontweight="bold")
    y_pos -= 0.125

plt.savefig("/mnt/user-data/outputs/customer_segmentation.png",
            dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())

# ══════════════════════════════════════════════════════════════════
# 8. CLUSTER SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════
print("\n[5] Final Cluster Summary:")
summary = df.groupby("Cluster_Name").agg(
    Customers=("Annual_Income_k", "count"),
    Avg_Income_k=("Annual_Income_k", "mean"),
    Avg_Spending_Score=("Spending_Score", "mean"),
    Avg_Purchases_per_Year=("Purchase_Frequency", "mean"),
    Avg_Order_Value=("Avg_Order_Value", "mean"),
).round(1)
print(summary.to_string())

import shutil
shutil.copy(__file__, "/mnt/user-data/outputs/customer_segmentation.py")
print("\n✓ Dashboard  → customer_segmentation.png")
print("✓ Source code → customer_segmentation.py")
print("\nDone! ✓")
