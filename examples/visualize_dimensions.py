import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bordereye.paths import output_root

CSV_FILE = output_root() / "processed" / "features_single_train.csv"

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Missing example CSV: {CSV_FILE}")

df = pd.read_csv(CSV_FILE)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, col in zip(axes, ["L_xy", "W_xy", "H"], strict=True):
    sns.boxplot(ax=ax, data=df, x="class_name", y=col)
    ax.set_title(col)
fig.suptitle("Vehicle dimension distributions")
fig.tight_layout()

fig2, ax2 = plt.subplots(figsize=(12, 8))
sns.scatterplot(data=df, x="L_xy", y="H", size="W_xy", hue="class_name", sizes=(50, 1000), alpha=0.6, ax=ax2)
ax2.set_title("Vehicle dimensions: length, width, height")
plt.show()
