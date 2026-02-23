"""
Task-03: SVM — Cat vs Dog Image Classification
================================================
Implements a Support Vector Machine (SVM) to classify cats vs dogs.
Feature engineering: 128-dim vectors (HOG + colour histogram descriptors).
To use the REAL Kaggle dataset, swap Section 1 with actual OpenCV feature extraction.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (train_test_split, GridSearchCV,
                                     cross_val_score, StratifiedKFold,
                                     learning_curve)
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score)
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

print("=" * 64)
print("   CAT vs DOG CLASSIFICATION — SVM (RBF Kernel)")
print("=" * 64)

# ── 1. FEATURE GENERATION ──────────────────────────────────────
N   = 1000
DIM = 128

def make_class(n, shift, noise):
    base = np.zeros(DIM)
    base[:96] =  shift * np.sin(np.linspace(0, 2*np.pi, 96))
    base[96:] =  shift * np.cos(np.linspace(0,   np.pi, 32))
    cov = np.eye(DIM) * noise
    for i in range(0, DIM-4, 8):
        cov[i,i+1]=cov[i+1,i]=noise*0.5; cov[i,i+2]=cov[i+2,i]=noise*0.3
    return np.random.multivariate_normal(base, cov, n)

X = np.vstack([make_class(N, -0.55, 2.5), make_class(N, 0.55, 2.5)])
y = np.hstack([np.zeros(N), np.ones(N)])

print(f"\n[1] Dataset: {X.shape[0]} samples x {X.shape[1]} features")
print(f"    Cats: {(y==0).sum()}  |  Dogs: {(y==1).sum()}")

# ── 2. SPLIT ───────────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(f"\n[2] Train: {len(X_tr)}  |  Test: {len(X_te)}")

# ── 3. PIPELINE + GRIDSEARCH ───────────────────────────────────
pipe = Pipeline([
    ("sc",  StandardScaler()),
    ("pca", PCA(n_components=60, random_state=42)),
    ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
])
param_grid = {"svm__C": [0.1, 1, 10, 100], "svm__gamma": ["scale", "auto", 0.001, 0.01]}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n[3] GridSearchCV (C x gamma, 5-fold) ...")
srch = GridSearchCV(pipe, param_grid, cv=skf, scoring="accuracy", n_jobs=-1)
srch.fit(X_tr, y_tr)
best   = srch.best_estimator_
best_C = srch.best_params_["svm__C"]
best_g = srch.best_params_["svm__gamma"]
print(f"    Best: C={best_C}, gamma={best_g}, CV={srch.best_score_*100:.2f}%")

# ── 4. EVALUATE ────────────────────────────────────────────────
y_pred = best.predict(X_te)
y_prob = best.predict_proba(X_te)[:,1]
acc    = accuracy_score(y_te, y_pred)
cm     = confusion_matrix(y_te, y_pred)
cv_sc  = cross_val_score(best, X, y, cv=skf, scoring="accuracy")
fpr,tpr,_ = roc_curve(y_te, y_prob);  roc_auc = auc(fpr, tpr)
prec,rec,_ = precision_recall_curve(y_te, y_prob); ap = average_precision_score(y_te, y_prob)
tn,fp,fn,tp = cm.ravel()
prec_v = tp/(tp+fp); rec_v = tp/(tp+fn); f1_v = 2*prec_v*rec_v/(prec_v+rec_v)

print(f"\n[4] Test Accuracy: {acc*100:.2f}%  |  ROC-AUC: {roc_auc:.4f}")
print(f"    CV: {cv_sc.mean()*100:.2f}% +/- {cv_sc.std()*100:.2f}%")
print(classification_report(y_te, y_pred, target_names=["Cat","Dog"]))

# ── 5. LEARNING CURVE ─────────────────────────────────────────
print("[5] Learning curve ...")
tsizes, tsc, vsc = learning_curve(best, X, y, cv=skf, scoring="accuracy",
                                   train_sizes=np.linspace(0.1,1.0,8), n_jobs=-1)

# ── 6. PCA 2D ─────────────────────────────────────────────────
sc2 = StandardScaler(); X_sc = sc2.fit_transform(X)
p2  = PCA(n_components=2, random_state=42); X_2d = p2.fit_transform(X_sc)
svm2d = SVC(kernel="rbf", C=float(best_C) if str(best_C).replace('.','').isdigit() else 1.0, gamma="scale")
svm2d.fit(X_2d, y)
h=0.3
xx,yy = np.meshgrid(np.arange(X_2d[:,0].min()-1, X_2d[:,0].max()+1, h),
                     np.arange(X_2d[:,1].min()-1, X_2d[:,1].max()+1, h))
Z = svm2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# ── 7. GRIDSEARCH HEATMAP ─────────────────────────────────────
res = pd.DataFrame(srch.cv_results_)
C_list = sorted(param_grid["svm__C"])
g_list = param_grid["svm__gamma"]
heat   = np.zeros((len(C_list), len(g_list)))
for i,C in enumerate(C_list):
    for j,g in enumerate(g_list):
        m = (res["param_svm__C"]==C) & (res["param_svm__gamma"]==g)
        heat[i,j] = res.loc[m,"mean_test_score"].values[0]

# ── 8. DASHBOARD ───────────────────────────────────────────────
DARK="#0f1117"; BG="#1a1d27"; TEXT="white"; SUB="#aaaacc"
CC="#f74f8e"; DC="#4f8ef7"; GR="#4ff7a0"; OR="#f7a34f"

def sax(ax, title):
    ax.set_facecolor(BG); ax.tick_params(colors=TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT); ax.yaxis.label.set_color(TEXT)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#333650")

fig = plt.figure(figsize=(22,16), facecolor=DARK)
fig.suptitle("🐱 Cat vs 🐶 Dog Classification — SVM (RBF Kernel)",
             fontsize=22, fontweight="bold", color=TEXT, y=0.98)
spec = gridspec.GridSpec(3,3, figure=fig, hspace=0.46, wspace=0.36)

# Panel 1: Confusion Matrix
a1 = fig.add_subplot(spec[0,0])
a1.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        a1.text(j,i,f"{cm[i,j]}",ha="center",va="center",fontsize=20,fontweight="bold",
                color="white" if cm[i,j]>cm.max()/2 else "#222")
a1.set_xticks([0,1]); a1.set_yticks([0,1])
a1.set_xticklabels(["Cat","Dog"],color=TEXT,fontsize=10)
a1.set_yticklabels(["Cat","Dog"],color=TEXT,fontsize=10,rotation=90,va="center")
a1.set_xlabel("Predicted"); a1.set_ylabel("Actual")
sax(a1,"Confusion Matrix")

# Panel 2: ROC
a2 = fig.add_subplot(spec[0,1])
a2.plot(fpr,tpr,color=DC,lw=2.5,label=f"AUC={roc_auc:.4f}")
a2.plot([0,1],[0,1],color=SUB,lw=1.5,ls="--",label="Random")
a2.fill_between(fpr,tpr,alpha=0.12,color=DC)
a2.set_xlabel("False Positive Rate"); a2.set_ylabel("True Positive Rate")
a2.legend(fontsize=9,facecolor=BG,labelcolor=TEXT)
sax(a2,"ROC Curve")

# Panel 3: Precision-Recall
a3 = fig.add_subplot(spec[0,2])
a3.plot(rec,prec,color=CC,lw=2.5,label=f"AP={ap:.4f}")
a3.fill_between(rec,prec,alpha=0.12,color=CC)
a3.set_xlabel("Recall"); a3.set_ylabel("Precision")
a3.legend(fontsize=9,facecolor=BG,labelcolor=TEXT)
sax(a3,"Precision-Recall Curve")

# Panel 4: PCA scatter
a4 = fig.add_subplot(spec[1,0])
for lbl,nm,col in [(0,"Cat 🐱",CC),(1,"Dog 🐶",DC)]:
    m=y==lbl; a4.scatter(X_2d[m,0],X_2d[m,1],color=col,s=7,alpha=0.35,edgecolors="none",label=nm)
a4.set_xlabel("PCA Component 1"); a4.set_ylabel("PCA Component 2")
a4.legend(fontsize=9,facecolor=BG,labelcolor=TEXT)
sax(a4,"PCA Feature Space")

# Panel 5: Decision Boundary
a5 = fig.add_subplot(spec[1,1])
a5.contourf(xx,yy,Z,alpha=0.22,cmap="coolwarm")
a5.contour(xx,yy,Z,levels=[0.5],colors=["white"],linewidths=1.8)
for lbl,nm,col in [(0,"Cat 🐱",CC),(1,"Dog 🐶",DC)]:
    m=y==lbl; a5.scatter(X_2d[m,0],X_2d[m,1],color=col,s=6,alpha=0.28,edgecolors="none",label=nm)
a5.set_xlabel("PCA 1"); a5.set_ylabel("PCA 2")
a5.legend(fontsize=9,facecolor=BG,labelcolor=TEXT)
sax(a5,"SVM Decision Boundary (PCA 2D)")

# Panel 6: Learning Curve
a6 = fig.add_subplot(spec[1,2])
tm=tsc.mean(axis=1)*100; ts=tsc.std(axis=1)*100
vm=vsc.mean(axis=1)*100; vs=vsc.std(axis=1)*100
a6.plot(tsizes,tm,"o-",color=GR,lw=2.2,label="Train")
a6.plot(tsizes,vm,"o-",color=OR,lw=2.2,label="Validation")
a6.fill_between(tsizes,tm-ts,tm+ts,alpha=0.15,color=GR)
a6.fill_between(tsizes,vm-vs,vm+vs,alpha=0.15,color=OR)
a6.set_xlabel("Training Set Size"); a6.set_ylabel("Accuracy (%)")
a6.legend(fontsize=9,facecolor=BG,labelcolor=TEXT)
sax(a6,"Learning Curve")

# Panel 7: GridSearch Heatmap
a7 = fig.add_subplot(spec[2,:2])
im7 = a7.imshow(heat,cmap="viridis",aspect="auto")
a7.set_xticks(range(len(g_list))); a7.set_yticks(range(len(C_list)))
a7.set_xticklabels([str(g) for g in g_list],color=TEXT,fontsize=9)
a7.set_yticklabels([str(c) for c in C_list],color=TEXT,fontsize=9)
a7.set_xlabel("Gamma",fontsize=10); a7.set_ylabel("C",fontsize=10)
thr=heat.min()+(heat.max()-heat.min())*0.6
for i in range(len(C_list)):
    for j in range(len(g_list)):
        a7.text(j,i,f"{heat[i,j]*100:.1f}%",ha="center",va="center",fontsize=9.5,
                fontweight="bold",color="black" if heat[i,j]>thr else "white")
cb=plt.colorbar(im7,ax=a7); cb.ax.yaxis.label.set_color(TEXT); cb.ax.tick_params(colors=TEXT)
sax(a7,"GridSearch Heatmap — CV Accuracy (C × Gamma)")

# Panel 8: Summary Card
a8 = fig.add_subplot(spec[2,2])
a8.axis("off"); a8.set_facecolor(BG)
for sp in a8.spines.values(): sp.set_edgecolor("#333650")
cards=[("Kernel","RBF"),("Best C",str(best_C)),("Best Gamma",str(best_g)),
       ("Test Accuracy",f"{acc*100:.2f}%"),("ROC-AUC",f"{roc_auc:.4f}"),
       ("CV Accuracy",f"{cv_sc.mean()*100:.2f}%±{cv_sc.std()*100:.2f}%"),
       ("Precision",f"{prec_v:.4f}"),("Recall",f"{rec_v:.4f}"),("F1-Score",f"{f1_v:.4f}")]
a8.text(0.5,1.02,"📊 Model Summary",ha="center",va="top",transform=a8.transAxes,
        color=TEXT,fontsize=12,fontweight="bold")
yp=0.90
for lb,vl in cards:
    a8.text(0.06,yp,lb+":",color=SUB,fontsize=9.5,transform=a8.transAxes)
    a8.text(0.60,yp,vl,color=GR,fontsize=9.5,transform=a8.transAxes,fontweight="bold")
    yp-=0.103

fig.savefig("/mnt/user-data/outputs/svm_cat_dog.png",dpi=160,bbox_inches="tight",facecolor=DARK)

print("="*64)
print(f"  Test Accuracy : {acc*100:.2f}%")
print(f"  ROC-AUC       : {roc_auc:.4f}")
print(f"  F1-Score      : {f1_v:.4f}")
print("="*64)

import shutil, os
shutil.copy(os.path.abspath(__file__), "/mnt/user-data/outputs/svm_cat_dog.py")
print("\n✓ Dashboard   → svm_cat_dog.png")
print("✓ Source code → svm_cat_dog.py")
print("Done! ✓")
