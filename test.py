import pandas as pd
from sklearn.metrics import roc_auc_score
s = pd.read_csv("big_scores.csv")
m = pd.read_csv("data/alerce_stamps_big/manifest.csv")[["file", "filtercode"]]
d = s.merge(m, on="file")
for b, g in d.groupby("filtercode"):
    print(b, len(g), "full", roc_auc_score(g.is_science, g.score_full),
          "control", roc_auc_score(g.is_science, g.score_control))
d["bin"] = pd.qcut(d.diff_mag, 4)
for k, g in d.groupby("bin"):
    print(k, "control", roc_auc_score(g.is_science, g.score_control))