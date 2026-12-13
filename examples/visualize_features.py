import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bordereye.paths import output_root

CSV_FILE = output_root() / "processed" / "features_single_train.csv"
FEATURES = ["L_xy", "W_xy", "H", "horiz_elong", "horiz_rect", "pca_ratio_maj_mid"]

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Missing example CSV: {CSV_FILE}")

df = pd.read_csv(CSV_FILE)
if "outlier_double" in df.columns:
    df = df[df["outlier_double"] == False]  # noqa: E712

plot_data = df[[*FEATURES, "class_name"]].dropna()
sns.pairplot(plot_data, hue="class_name", diag_kind="hist", plot_kws={"alpha": 0.5, "s": 20})
plt.suptitle("Vehicle feature distributions", y=1.02)
plt.show()
