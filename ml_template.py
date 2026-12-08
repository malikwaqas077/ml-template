# %% [markdown]
# # Machine learning analysis
# Change the three settings in the next cell, then click **Kernel > Restart & Run All**.

# %%
# ===================== SETTINGS (only change these) =====================
DATA_FILE = "data.csv"     # csv or xlsx file name, in the same folder as this notebook
TARGET = None              # column to predict, e.g. "alarm". None = use the last column.
                           # Write "none" (in quotes) if there is no target -> clustering
DROP_COLUMNS = []          # columns you want removed, e.g. ["id", "timestamp"]
# ========================================================================

# %%
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor, IsolationForest)
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             roc_auc_score, mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score)
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
plt.rcParams["figure.figsize"] = (8, 4.5)
RANDOM_STATE = 42
try:
    display
except NameError:          # running as a plain .py script instead of Jupyter
    display = print
notes = []   # findings collected along the way, printed in the summary at the end

# %% [markdown]
# ## 1. Load and look at the data

# %%
if DATA_FILE.lower().endswith((".xlsx", ".xls")):
    df = pd.read_excel(DATA_FILE)
else:
    df = pd.read_csv(DATA_FILE)
    if df.shape[1] == 1:                       # maybe it uses ; as separator
        df = pd.read_csv(DATA_FILE, sep=";")
df.columns = [str(c).strip() for c in df.columns]
print("Rows, columns:", df.shape)
display(df.head())
print("\nColumn types:"); print(df.dtypes)
print("\nMissing values per column:"); print(df.isna().sum()[df.isna().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())
display(df.describe(include="all").T)

# %% [markdown]
# ## 2. Clean the data

# %%
start_rows = len(df)
df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

# duplicates
n_dup = df.duplicated().sum()
df = df.drop_duplicates()
if n_dup: notes.append(f"Removed {n_dup} duplicate rows.")

# target
if TARGET is None:
    TARGET = df.columns[-1]
UNSUPERVISED = str(TARGET).lower() == "none"

if not UNSUPERVISED:
    # tidy text labels (" Yes", "yes " -> "yes")
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().replace({"nan": np.nan, "none": np.nan, "": np.nan})
    n_missing_target = df[TARGET].isna().sum()
    df = df.dropna(subset=[TARGET])
    if n_missing_target: notes.append(f"Dropped {n_missing_target} rows with no target value.")

# columns that cannot help: constant, ID-like, mostly empty, free text / dates
dropped = []
for c in list(df.columns):
    if c == TARGET:
        continue
    s = df[c]
    if s.nunique(dropna=True) <= 1:
        dropped.append((c, "constant")); continue
    if s.isna().mean() > 0.6:
        dropped.append((c, "more than 60% missing")); continue
    if not pd.api.types.is_numeric_dtype(s):
        # try numbers stored as text
        conv = pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")
        if conv.notna().mean() > 0.9:
            df[c] = conv; continue
        # dates/times
        try:
            parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() > 0.9:
                dropped.append((c, "date/time")); continue
        except Exception:
            pass
        if s.nunique() > 50:
            dropped.append((c, "text with too many different values")); continue
    name = c.lower()
    if name == "id" or name.endswith("_id") or name.endswith(" id") or name in ("index", "unnamed: 0") \
            or (pd.api.types.is_integer_dtype(s) and s.nunique() == len(s)):
        dropped.append((c, "ID-like (every value unique)")); continue
df = df.drop(columns=[c for c, _ in dropped])
for c, why in dropped:
    print(f"Dropped column '{c}': {why}")
if dropped:
    notes.append("Dropped columns: " + ", ".join(f"{c} ({w})" for c, w in dropped) + ".")

print(f"\nRows: {start_rows} -> {len(df)}   Columns now: {df.shape[1]}")

# %% [markdown]
# ## 3. Decide the task type and split features / target

# %%
if UNSUPERVISED:
    TASK = "clustering"
    X = df.copy()
else:
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y) or y.nunique() <= 10:
        TASK = "classification"
        y = y.astype(str)
    else:
        TASK = "regression"
        y = pd.to_numeric(y, errors="coerce")

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]
print("Task:", TASK.upper())
print("Numeric features:", num_cols)
print("Categorical features:", cat_cols)
IMBALANCED = False
if TASK == "classification":
    counts = y.value_counts()
    print("\nClass counts:"); print(counts)
    ratio = counts.max() / counts.min()
    if ratio > 3:
        IMBALANCED = True
        notes.append(f"Classes are imbalanced (largest/smallest = {ratio:.1f}), so I used class weights "
                     "and judged models on macro F1 and balanced accuracy, not plain accuracy.")

# %% [markdown]
# ## 4. Explore with plots

# %%
if not UNSUPERVISED:
    if TASK == "classification":
        y.value_counts().plot(kind="bar", title=f"Target: {TARGET}")
    else:
        y.plot(kind="hist", bins=30, title=f"Target: {TARGET}")
    plt.tight_layout(); plt.show()

if num_cols:
    X[num_cols].hist(bins=25, figsize=(12, 2.5 * ((len(num_cols) + 3) // 4)), layout=(-1, 4))
    plt.suptitle("Numeric features"); plt.tight_layout(); plt.show()

corr_df = X[num_cols].copy()
if TASK == "regression":
    corr_df[TARGET] = y
if corr_df.shape[1] >= 2:
    corr = corr_df.corr()
    fig, ax = plt.subplots(figsize=(1 + 0.5 * len(corr), 0.8 + 0.45 * len(corr)))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    plt.colorbar(im); ax.set_title("Correlation"); plt.tight_layout(); plt.show()
    high = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:]
            if abs(corr.loc[a, b]) > 0.9 and TARGET not in (a, b)]
    for a, b, v in high:
        print(f"Highly correlated features: {a} and {b} ({v:.2f})")

# %% [markdown]
# ## 5. Leakage check
# A feature that predicts the target almost perfectly on its own is usually information you would not
# have in real life (recorded after the event). Those get removed.

# %%
leaky = []
if not UNSUPERVISED:
    for c in X.columns:
        xc = X[[c]].copy()
        if c in cat_cols:
            xc = pd.get_dummies(xc.astype(str))
        xc = xc.fillna(xc.median(numeric_only=True)).fillna(0)
        if TASK == "classification":
            m = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
            score = cross_validate(m, xc, y, cv=3, scoring="balanced_accuracy")["test_score"].mean()
            if score > 0.97: leaky.append((c, score))
        else:
            m = DecisionTreeRegressor(max_depth=4, random_state=RANDOM_STATE)
            score = cross_validate(m, xc, y, cv=3, scoring="r2")["test_score"].mean()
            if score > 0.97: leaky.append((c, score))
    for c, s in leaky:
        print(f"LEAKAGE SUSPECT: '{c}' alone scores {s:.3f}. Removing it.")
    if leaky:
        X = X.drop(columns=[c for c, _ in leaky])
        num_cols = [c for c in num_cols if c in X.columns]
        cat_cols = [c for c in cat_cols if c in X.columns]
        notes.append("Removed likely leakage: " + ", ".join(f"'{c}' (predicts the target almost perfectly alone)"
                                                       for c, _ in leaky) + ".")
    else:
        print("No single feature predicts the target almost perfectly. Good.")

# %% [markdown]
# ## 6. Preprocessing pipeline
# Missing numbers -> median, missing categories -> most common, numbers scaled, categories one-hot encoded.
# It sits inside a Pipeline so it is fitted on training data only (no leakage from the test set).

# %%
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)]), cat_cols),
])
notes.insert(0, f"Task: {TASK}" + ("" if UNSUPERVISED else f", predicting '{TARGET}'") +
             f". {len(df)} rows; using {len(num_cols)} numeric and {len(cat_cols)} categorical features.")
if X.isna().sum().sum():
    notes.append("Filled missing values: median for numbers, most common value for categories.")

# %% [markdown]
# ## 7. Train / test split and model comparison (5-fold cross-validation)

# %%
if not UNSUPERVISED:
    strat = y if TASK == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE,
                                                        stratify=strat)
    print("Train:", X_train.shape, " Test:", X_test.shape)

    if TASK == "classification":
        models = {
            "Baseline (most common class)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=RANDOM_STATE),
            "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    random_state=RANDOM_STATE, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        }
        min_class = y_train.value_counts().min()
        cv = StratifiedKFold(n_splits=max(2, min(5, min_class)), shuffle=True, random_state=RANDOM_STATE)
        scoring = {"f1_macro": "f1_macro", "balanced_acc": "balanced_accuracy", "accuracy": "accuracy"}
        main = "balanced_acc" if IMBALANCED else "f1_macro"   # imbalanced: reward catching the rare class
    else:
        models = {
            "Baseline (mean)": DummyRegressor(),
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        }
        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}
        main = "r2"

    rows = []
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocess), ("model", model)])
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        row = {"model": name}
        for k in scoring:
            vals = res[f"test_{k}"]
            row[k] = -vals.mean() if k in ("rmse", "mae") else vals.mean()
        row["std"] = res[f"test_{main}"].std()
        rows.append(row)
        print(f"{name:30s} {main} = {row[main]:.3f} (+/- {row['std']:.3f})")
    results = pd.DataFrame(rows).set_index("model").sort_values(main, ascending=False)
    display(results.round(3))

    results[main].sort_values().plot(kind="barh", xerr=results["std"], title=f"Cross-validated {main}")
    plt.tight_layout(); plt.show()

    candidates = results.drop(index=[i for i in results.index if i.startswith("Baseline")])
    best_name = candidates.index[0]
    print("Best model:", best_name)
    notes.append(f"Compared {len(models)} models with {cv.get_n_splits()}-fold cross-validation on the training set "
                 f"(80%). Best: {best_name} ({main} {results.loc[best_name, main]:.3f} vs baseline "
                 f"{results.loc[[i for i in results.index if i.startswith('Baseline')][0], main]:.3f}).")

# %% [markdown]
# ## 8. Final model on the held-out test set

# %%
if not UNSUPERVISED:
    best = Pipeline([("prep", preprocess), ("model", models[best_name])])
    best.fit(X_train, y_train)
    pred = best.predict(X_test)

    if TASK == "classification":
        print(classification_report(y_test, pred, digits=3))
        labels = sorted(y.unique())
        cm = confusion_matrix(y_test, pred, labels=labels)
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues", xticks_rotation=45)
        plt.title(f"Confusion matrix: {best_name}"); plt.tight_layout(); plt.show()
        from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
        f1 = f1_score(y_test, pred, average="macro")
        bal = balanced_accuracy_score(y_test, pred)
        acc = accuracy_score(y_test, pred)
        extra = ""
        if len(labels) == 2 and hasattr(best, "predict_proba"):
            auc = roc_auc_score(y_test, best.predict_proba(X_test)[:, 1])
            print(f"ROC AUC: {auc:.3f}")
            extra = f", ROC AUC {auc:.3f}"
        notes.append(f"Test set: macro F1 {f1:.3f}, balanced accuracy {bal:.3f}, accuracy {acc:.3f}{extra}.")
        # which class is missed most
        per_class_recall = cm.diagonal() / cm.sum(axis=1).clip(min=1)
        worst = labels[int(np.argmin(per_class_recall))]
        notes.append(f"Weakest class: '{worst}' (recall {per_class_recall.min():.2f}).")
    else:
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        print(f"MAE  {mae:.3f}\nRMSE {rmse:.3f}\nR2   {r2:.3f}")
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        ax[0].scatter(y_test, pred, alpha=0.5)
        lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
        ax[0].plot(lims, lims, "r--"); ax[0].set_xlabel("Actual"); ax[0].set_ylabel("Predicted")
        ax[0].set_title("Predicted vs actual")
        ax[1].scatter(pred, y_test - pred, alpha=0.5); ax[1].axhline(0, color="r", ls="--")
        ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Error"); ax[1].set_title("Residuals")
        plt.tight_layout(); plt.show()
        notes.append(f"Test set: R2 {r2:.3f}, RMSE {rmse:.3f}, MAE {mae:.3f} "
                     f"(target ranges {y.min():.3g} to {y.max():.3g}).")

# %% [markdown]
# ## 9. Which features matter (permutation importance on the test set)

# %%
if not UNSUPERVISED:
    perm = permutation_importance(best, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE,
                                  scoring=("balanced_accuracy" if IMBALANCED else "f1_macro") if TASK == "classification" else "r2")
    imp = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
    imp.tail(15).plot(kind="barh", title="Feature importance (drop in score when shuffled)")
    plt.tight_layout(); plt.show()
    top = imp.sort_values(ascending=False)
    print(top.round(4))
    notes.append("Most important features: " + ", ".join(top[top > 0].index[:3]) + ".")
    useless = top[top <= 0].index.tolist()
    if useless:
        notes.append("Features adding nothing (could be removed): " + ", ".join(useless[:6]) + ".")

# %% [markdown]
# ## 10. Clustering (only runs when TARGET = "none")

# %%
if UNSUPERVISED:
    Xp = preprocess.fit_transform(X)
    ks = range(2, 9)
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xp)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Xp, km.labels_, sample_size=min(3000, len(Xp)), random_state=RANDOM_STATE))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(list(ks), inertia, "o-"); ax[0].set_title("Elbow (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(list(ks), sil, "o-"); ax[1].set_title("Silhouette (higher is better)"); ax[1].set_xlabel("k")
    plt.tight_layout(); plt.show()
    best_k = list(ks)[int(np.argmax(sil))]
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Xp)
    df["cluster"] = km.labels_
    iso = IsolationForest(contamination=0.03, random_state=RANDOM_STATE).fit(Xp)
    df["anomaly"] = iso.predict(Xp) == -1
    pc = PCA(n_components=2).fit_transform(Xp)
    plt.scatter(pc[:, 0], pc[:, 1], c=km.labels_, cmap="tab10", s=12)
    plt.scatter(pc[df["anomaly"], 0], pc[df["anomaly"], 1], facecolors="none", edgecolors="red", s=50,
                label="anomaly")
    plt.legend(); plt.title(f"KMeans, k={best_k} (PCA view)"); plt.show()
    print("Cluster sizes:"); print(df["cluster"].value_counts().sort_index())
    print("\nAverage of each feature per cluster:")
    display(df.groupby("cluster")[num_cols].mean().round(2))
    notes.append(f"Best number of clusters by silhouette score: {best_k} (silhouette {max(sil):.3f}).")
    notes.append(f"Isolation Forest flagged {int(df['anomaly'].sum())} rows as anomalies (about 3%).")

# %% [markdown]
# ## 11. Summary (read this out when presenting)

# %%
print("SUMMARY")
print("=" * 60)
for i, n in enumerate(notes, 1):
    print(f"{i}. {n}")
print("""
Limitations and next steps:
- Results come from one dataset; I would check them on new data from another site or time period.
- Tune the best model's settings (e.g. number of trees, depth) with a grid search.
- If the classes are imbalanced, choose the decision threshold based on the cost of a missed alarm
  versus a false alarm (in fire and gas, a missed detection is usually much worse).
- Talk to engineers about the most important features to check they make physical sense.
""")
