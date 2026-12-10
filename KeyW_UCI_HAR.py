import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "UCI_HAR_results"
ZIP_PATH = DATA_DIR / "uci_har.zip"
URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

def get_dataset():
    def find_root():
        for item in DATA_DIR.rglob("features.txt"):
            candidate = item.parent
            required = [
                candidate / "train" / "X_train.txt",
                candidate / "train" / "y_train.txt",
                candidate / "test" / "X_test.txt",
                candidate / "test" / "y_test.txt",
                candidate / "activity_labels.txt",
            ]
            if all(p.is_file() for p in required):
                return candidate
        return None

    found = find_root()
    if found is not None:
        print(f"Using dataset: {found}")
        return found

    urls = [
        URL,
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip",
    ]

    def archive_has_dataset(path):
        try:
            with zipfile.ZipFile(path) as z:
                names = [n.replace("\\", "/").lower() for n in z.namelist()]
                good = (
                    any(n.endswith("/features.txt") for n in names)
                    and any(n.endswith("/train/x_train.txt") for n in names)
                    and any(n.endswith("/test/x_test.txt") for n in names)
                    and any(n.endswith("/activity_labels.txt") for n in names)
                )
                return good, names[:30]
        except (zipfile.BadZipFile, OSError):
            return False, []

    valid, entries = archive_has_dataset(ZIP_PATH) if ZIP_PATH.exists() else (False, [])
    if not valid:
        ZIP_PATH.unlink(missing_ok=True)
        last_error = None
        for url in urls:
            try:
                print(f"Downloading UCI HAR dataset from: {url}")
                request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    data = response.read()
                ZIP_PATH.write_bytes(data)
                valid, entries = archive_has_dataset(ZIP_PATH)
                if valid:
                    break
                ZIP_PATH.unlink(missing_ok=True)
                last_error = RuntimeError(
                    "The downloaded file is not the expected UCI HAR ZIP archive."
                )
            except Exception as exc:
                ZIP_PATH.unlink(missing_ok=True)
                last_error = exc
        if not valid:
            raise RuntimeError(
                "Could not obtain a valid UCI HAR archive. "
                "The downloaded archive did not contain features.txt, train/X_train.txt, "
                "test/X_test.txt and activity_labels.txt. "
                f"Last error: {last_error}"
            )

    print("Extracting dataset...")
    try:
        with zipfile.ZipFile(ZIP_PATH) as z:
            bad_file = z.testzip()
            if bad_file is not None:
                raise zipfile.BadZipFile(f"Corrupted file: {bad_file}")
            z.extractall(DATA_DIR)
    except (zipfile.BadZipFile, OSError) as exc:
        ZIP_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            "The UCI HAR ZIP file is damaged. Delete data/uci_har.zip and run again."
        ) from exc

    found = find_root()
    if found is None:
        sample = [str(p.relative_to(DATA_DIR)) for p in DATA_DIR.rglob("*") if p.is_file()]
        sample = sample[:40]
        raise FileNotFoundError(
            "The ZIP contains files, but the expected UCI HAR directory structure "
            "was not found. First extracted files: " + repr(sample)
        )

    print(f"Dataset located: {found}")
    return found

def load_data(root):
    names = pd.read_csv(root / "features.txt", sep=r"\s+", header=None)[1].tolist()
    seen = {}
    unique_names = []
    for name in names:
        count = seen.get(name, 0) + 1
        seen[name] = count
        unique_names.append(name if count == 1 else f"{name}_{count}")
    x_train = pd.read_csv(root / "train" / "X_train.txt", sep=r"\s+", header=None)
    x_test = pd.read_csv(root / "test" / "X_test.txt", sep=r"\s+", header=None)
    x_train.columns = unique_names
    x_test.columns = unique_names
    y_train = pd.read_csv(root / "train" / "y_train.txt", header=None)[0].to_numpy()
    y_test = pd.read_csv(root / "test" / "y_test.txt", header=None)[0].to_numpy()
    s_train = pd.read_csv(root / "train" / "subject_train.txt", header=None)[0]
    s_test = pd.read_csv(root / "test" / "subject_test.txt", header=None)[0]
    labels = pd.read_csv(root / "activity_labels.txt", sep=r"\s+", header=None, index_col=0)[1].to_dict()
    return x_train, x_test, y_train, y_test, s_train, s_test, labels

def feature_indices(names, prefixes):
    return [i for i, name in enumerate(names) if name.startswith(prefixes)]

def make_pipeline(model, use_pca=False):
    steps = [("scale", StandardScaler())]
    if use_pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full")))
    steps.append(("model", model))
    return Pipeline(steps)

def main():
    root = get_dataset()
    x_train, x_test, y_train, y_test, s_train, s_test, labels = load_data(root)
    names = list(x_train.columns)
    activities = [labels[i] for i in sorted(labels)]

    print(f"Train: {x_train.shape}, Test: {x_test.shape}")
    print(f"Train subjects: {s_train.nunique()}, Test subjects: {s_test.nunique()}")
    print(f"Subject overlap: {len(set(s_train) & set(s_test))}")

    counts = pd.Series(np.r_[y_train, y_test]).map(labels).value_counts().reindex(activities)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=counts.index, y=counts.values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Samples")
    plt.title("UCI HAR Activity Distribution")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "activity_distribution.png", dpi=300)
    plt.close()

    corr_idx = np.arange(min(40, len(names)))
    corr = x_train.iloc[:, corr_idx].corr()
    plt.figure(figsize=(13, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, xticklabels=False, yticklabels=False)
    plt.title("Feature Correlation Heatmap (First 40 Features)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_correlation.png", dpi=300)
    plt.close()

    accel_idx = feature_indices(names, ("tBodyAcc", "tGravityAcc", "fBodyAcc"))
    gyro_idx = feature_indices(names, ("tBodyGyro", "fBodyGyro"))
    experiments = {
        "All features": (list(range(len(names))), False),
        "Accelerometer": (accel_idx, False),
        "Gyroscope": (gyro_idx, False),
        "All features + PCA": (list(range(len(names))), True)
    }

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42),
        "SVM": SVC(C=5, kernel="rbf", gamma="scale")
    }

    results = []
    fitted = {}
    for exp_name, (idx, use_pca) in experiments.items():
        if not idx:
            print(f"Skipping {exp_name}: no matching features.")
            continue
        a, b = x_train.iloc[:, idx], x_test.iloc[:, idx]
        for model_name, model in models.items():
            print(f"Running: {exp_name} | {model_name}")
            pipe = make_pipeline(model, use_pca)
            pipe.fit(a, y_train)
            pred = pipe.predict(b)
            p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="weighted", zero_division=0)
            results.append({
                "Experiment": exp_name,
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision_weighted": p,
                "Recall_weighted": r,
                "F1_weighted": f,
                "Feature_count": len(idx),
                "PCA_components": int(pipe.named_steps["pca"].n_components_) if use_pca else np.nan
            })
            fitted[(exp_name, model_name)] = (pipe, pred, idx)
            if exp_name == "All features" and model_name == "Random Forest":
                importances = pipe.named_steps["model"].feature_importances_
                top = np.argsort(importances)[-20:][::-1]
                importance_df = pd.DataFrame({"Feature": np.array(names)[idx][top], "Importance": importances[top]})
                importance_df.to_csv(OUT_DIR / "top_feature_importance.csv", index=False)
                plt.figure(figsize=(10, 7))
                sns.barplot(data=importance_df, x="Importance", y="Feature")
                plt.title("Top 20 Random Forest Features")
                plt.tight_layout()
                plt.savefig(OUT_DIR / "feature_importance.png", dpi=300)
                plt.close()

    result_df = pd.DataFrame(results).sort_values("F1_weighted", ascending=False)
    result_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison:")
    print(result_df.to_string(index=False))

    best = result_df.iloc[0]
    key = (best["Experiment"], best["Model"])
    pipe, pred, idx = fitted[key]
    report = classification_report(y_test, pred, target_names=activities, zero_division=0)
    (OUT_DIR / "best_model_classification_report.txt").write_text(report, encoding="utf-8")
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=activities, yticklabels=activities)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion Matrix: {best['Experiment']} / {best['Model']}")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "best_confusion_matrix.png", dpi=300)
    plt.close()

    plot_df = result_df.copy()
    plot_df["Setting"] = plot_df["Experiment"] + "\n" + plot_df["Model"]
    plt.figure(figsize=(13, 6))
    sns.barplot(data=plot_df, x="Setting", y="F1_weighted")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Weighted F1-score")
    plt.title("Model and Feature-Setting Comparison")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "model_comparison.png", dpi=300)
    plt.close()

    pca = PCA(n_components=0.95, svd_solver="full")
    pca.fit(StandardScaler().fit_transform(x_train))
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(1, len(cumulative) + 1), cumulative)
    plt.axhline(0.95, linestyle="--")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Cumulative Explained Variance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pca_variance.png", dpi=300)
    plt.close()

    print(f"\nBest result: {best['Experiment']} | {best['Model']} | F1={best['F1_weighted']:.4f}")
    print(f"All results saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
