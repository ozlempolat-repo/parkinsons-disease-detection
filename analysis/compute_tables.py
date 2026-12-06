"""Summary tables and bootstrap confidence intervals for Experiment 2.

Usage:
    python compute_tables.py RESULTS_DIR

RESULTS_DIR must contain the output folders written by the notebooks:
    sonuclar_{model}_{head}_group5fold       (folds grouped by drawing)
    sonuclar_{model}_{head}_volunteer5fold   (folds grouped by volunteer code)
with head in {default, random, gwo}.
"""
import os, re, sys
import numpy as np, pandas as pd

MODELS = ["DenseNet121", "EfficientNetB0", "InceptionV3", "MobileNetV2", "ResNet50", "Xception"]
HEADS = ["default", "random", "gwo"]
GROUPINGS = {"drawing": "group5fold", "volunteer": "volunteer5fold"}
N_BOOT, SEED = 5000, 0

def load(root, model, head, suffix):
    d = os.path.join(root, f"sonuclar_{model}_{head}_{suffix}")
    folds = pd.read_excel(os.path.join(d, "tum_foldlarin_sonuclari.xlsx"))
    pred = pd.read_excel(os.path.join(d, "goruntu_bazli_tahminler.xlsx"))
    pred["file"] = pred.filepath.map(lambda s: re.split(r"[\\/]", s)[-1])
    pred["volunteer"] = pred.file.str.extract(r"^(V\d+[HP])")[0]
    return folds, pred.sort_values("file").reset_index(drop=True)

def main(root):
    rng = np.random.default_rng(SEED)
    summary, diffs = [], []
    for g, suffix in GROUPINGS.items():
        preds = {}
        for m in MODELS:
            for h in HEADS:
                folds, pred = load(root, m, h, suffix)
                preds[m, h] = pred
                row = {"grouping": g, "model": m, "head": h}
                for k in ["accuracy", "precision", "sensitivity", "specificity", "f1_score", "auc"]:
                    row[k] = f"{folds[k].mean()*100:.2f} ± {folds[k].std()*100:.2f}"
                summary.append(row)
        vol = preds[MODELS[0], "gwo"].volunteer.values
        groups = [np.where(vol == v)[0] for v in np.unique(vol)]
        for m in MODELS:
            c = {h: preds[m, h].correct.values.astype(float) for h in HEADS}
            for a, b in [("gwo", "default"), ("random", "default"), ("gwo", "random")]:
                d = c[a] - c[b]
                boot = [d[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
                        for _ in range(N_BOOT)]
                diffs.append({"grouping": g, "model": m, "comparison": f"{a} - {b}",
                              "difference": round(d.mean()*100, 2),
                              "ci_low": round(np.percentile(boot, 2.5)*100, 2),
                              "ci_high": round(np.percentile(boot, 97.5)*100, 2)})
    pd.DataFrame(summary).to_csv("summary_metrics.csv", index=False)
    pd.DataFrame(diffs).to_csv("accuracy_differences_95ci.csv", index=False)
    print("Wrote summary_metrics.csv and accuracy_differences_95ci.csv")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
