"""
Task-01: Linear Regression Model for House Price Prediction
=============================================================
Predicts house prices based on:
  - Square footage (GrLivArea)
  - Number of bedrooms (BedroomAbvGr)
  - Number of bathrooms (FullBath + 0.5 * HalfBath)

Dataset: Synthetic data modelled after the Kaggle House Prices dataset
(Replace with actual Kaggle CSV if available)
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ── 1. Generate / Load Data ────────────────────────────────────────────────────
print("=" * 60)
print("  HOUSE PRICE PREDICTION — LINEAR REGRESSION")
print("=" * 60)

N = 1000   # number of samples

sqft       = np.random.randint(500, 5000, N).astype(float)
bedrooms   = np.random.choice([1, 2, 3, 4, 5, 6], N,
                               p=[0.05, 0.15, 0.40, 0.28, 0.09, 0.03])
full_bath  = np.random.choice([1, 2, 3, 4], N,
                               p=[0.25, 0.55, 0.16, 0.04])
half_bath  = np.random.choice([0, 1, 2],   N,
                               p=[0.50, 0.40, 0.10])
bathrooms  = full_bath + 0.5 * half_bath

# True relationship + realistic noise
price = (
    50_000
    + 85   * sqft
    + 8_000 * bedrooms
    + 15_000 * bathrooms
    + np.random.normal(0, 18_000, N)
).clip(min=30_000)

df = pd.DataFrame({
    "SqFt":      sqft,
    "Bedrooms":  bedrooms,
    "Bathrooms": bathrooms,
    "Price":     price,
})

# ── 2. Exploratory Data Analysis ───────────────────────────────────────────────
print("\n[1] Dataset Overview")
print(f"    Shape : {df.shape}")
print(df.describe().round(2).to_string())

# ── 3. Feature Engineering ─────────────────────────────────────────────────────
features = ["SqFt", "Bedrooms", "Bathrooms"]
X = df[features]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n[2] Train / Test Split: {len(X_train)} / {len(X_test)}")

# ── 4. Model Training ──────────────────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

# ── 5. Evaluation ─────────────────────────────────────────────────────────────
y_pred  = model.predict(X_test)

mae   = mean_absolute_error(y_test, y_pred)
mse   = mean_squared_error(y_test, y_pred)
rmse  = np.sqrt(mse)
r2    = r2_score(y_test, y_pred)
cv_r2 = cross_val_score(model, X, y, cv=5, scoring="r2").mean()

print("\n[3] Model Coefficients")
print(f"    Intercept : ${model.intercept_:,.2f}")
for feat, coef in zip(features, model.coef_):
    print(f"    {feat:12s}: ${coef:,.2f}")

print("\n[4] Performance Metrics (Test Set)")
print(f"    MAE  : ${mae:,.2f}")
print(f"    RMSE : ${rmse:,.2f}")
print(f"    R²   : {r2:.4f}  ({r2*100:.2f}%)")
print(f"    CV R²: {cv_r2:.4f}  (5-fold cross-validation)")

# ── 6. Sample Predictions ──────────────────────────────────────────────────────
print("\n[5] Sample Predictions")
samples = pd.DataFrame({
    "SqFt":     [1200, 2500, 3800],
    "Bedrooms": [2,    4,    5   ],
    "Bathrooms":[1.5,  2.5,  3.5 ],
})
preds = model.predict(samples)
for _, row in samples.iterrows():
    idx = _ 
for i, (_, row) in enumerate(samples.iterrows()):
    print(f"    {int(row.SqFt):,} sqft | {int(row.Bedrooms)} bed | "
          f"{row.Bathrooms} bath  →  Predicted: ${preds[i]:,.0f}")

# ── 7. Visualisations ──────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14), facecolor="#0f1117")
fig.suptitle("House Price Prediction — Linear Regression",
             fontsize=20, fontweight="bold", color="white", y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

ACCENT  = "#4f8ef7"
ORANGE  = "#f7a34f"
GREEN   = "#4ff7a0"
BG      = "#1a1d27"
TEXT    = "white"

def style_ax(ax, title):
    ax.set_facecolor(BG)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333650")

# ── Plot 1: Actual vs Predicted ────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test/1e3, y_pred/1e3, alpha=0.4, s=18, color=ACCENT, edgecolors="none")
lim = [min(y_test.min(), y_pred.min())/1e3 - 10,
       max(y_test.max(), y_pred.max())/1e3 + 10]
ax1.plot(lim, lim, color=ORANGE, lw=2, linestyle="--", label="Perfect fit")
ax1.set_xlim(lim); ax1.set_ylim(lim)
ax1.set_xlabel("Actual Price ($k)"); ax1.set_ylabel("Predicted Price ($k)")
ax1.legend(fontsize=8, facecolor=BG, labelcolor=TEXT)
ax1.text(0.05, 0.88, f"R² = {r2:.3f}", transform=ax1.transAxes,
         color=GREEN, fontsize=11, fontweight="bold")
style_ax(ax1, "Actual vs Predicted")

# ── Plot 2: Residuals ──────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
residuals = y_test - y_pred
ax2.scatter(y_pred/1e3, residuals/1e3, alpha=0.4, s=18, color=ORANGE, edgecolors="none")
ax2.axhline(0, color=ACCENT, lw=2, linestyle="--")
ax2.set_xlabel("Predicted Price ($k)"); ax2.set_ylabel("Residuals ($k)")
style_ax(ax2, "Residuals vs Predicted")

# ── Plot 3: Residual Distribution ─────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(residuals/1e3, bins=35, color=ACCENT, edgecolor=BG, alpha=0.85)
ax3.axvline(0, color=ORANGE, lw=2, linestyle="--")
ax3.set_xlabel("Residuals ($k)"); ax3.set_ylabel("Frequency")
style_ax(ax3, "Residual Distribution")

# ── Plot 4: Price vs Square Footage ──────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
sc = ax4.scatter(df["SqFt"], df["Price"]/1e3, c=df["Bedrooms"],
                 cmap="plasma", alpha=0.4, s=15, edgecolors="none")
plt.colorbar(sc, ax=ax4, label="Bedrooms").ax.yaxis.label.set_color(TEXT)
ax4.set_xlabel("Square Footage"); ax4.set_ylabel("Price ($k)")
style_ax(ax4, "Price vs Square Footage")

# ── Plot 5: Feature Coefficients ──────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
coef_colors = [ACCENT if c > 0 else "#f74f4f" for c in model.coef_]
bars = ax5.barh(features, model.coef_, color=coef_colors, edgecolor=BG, height=0.5)
ax5.axvline(0, color=TEXT, lw=0.8)
for bar, val in zip(bars, model.coef_):
    ax5.text(val + (800 if val > 0 else -800), bar.get_y() + bar.get_height()/2,
             f"${val:,.0f}", va="center",
             ha="left" if val > 0 else "right",
             color=TEXT, fontsize=8)
ax5.set_xlabel("Coefficient Value ($)")
style_ax(ax5, "Feature Coefficients")

# ── Plot 6: Metrics Summary ────────────────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis("off")
metrics = [
    ("R² Score",           f"{r2:.4f}"),
    ("CV R² (5-fold)",     f"{cv_r2:.4f}"),
    ("MAE",                f"${mae:,.0f}"),
    ("RMSE",               f"${rmse:,.0f}"),
    ("Train Samples",      f"{len(X_train):,}"),
    ("Test Samples",       f"{len(X_test):,}"),
    ("Features",           "SqFt, Beds, Baths"),
    ("Intercept",          f"${model.intercept_:,.0f}"),
]
y_pos = 0.92
for label, value in metrics:
    ax6.text(0.08, y_pos, label + ":", color="#aaaacc", fontsize=10, transform=ax6.transAxes)
    ax6.text(0.62, y_pos, value,       color=GREEN,     fontsize=10, transform=ax6.transAxes,
             fontweight="bold")
    y_pos -= 0.11
ax6.set_title("Model Summary", color=TEXT, fontsize=11, fontweight="bold", pad=8)
ax6.set_facecolor(BG)
for spine in ax6.spines.values():
    spine.set_edgecolor("#333650")

plt.savefig("/mnt/user-data/outputs/house_price_regression.png",
            dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
print("\n[6] Dashboard saved → house_price_regression.png")

# Save the script itself
import shutil
shutil.copy(__file__, "/mnt/user-data/outputs/house_price_regression.py")
print("[7] Source code saved  → house_price_regression.py")
print("\nDone! ✓")
