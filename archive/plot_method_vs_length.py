import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==== Load data ====
df = pd.read_csv("size_score_df.csv")

# ==== Subset columns ====
sub = df[["method_0p7", "length"]].dropna()

# ==== Plot ====
plt.figure(figsize=(14, 8))
sns.boxplot(
    data=sub,
    x="method_0p7",
    y="length",
    showfliers=True,
    width=0.6
)

# ==== Set all font sizes ====
fontsize = 20
plt.title("Length Distribution per Method", fontsize=fontsize)
plt.xlabel("method_0p7", fontsize=fontsize)
plt.ylabel("length", fontsize=fontsize)
plt.xticks(fontsize=fontsize)
plt.yticks(fontsize=fontsize)

plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

# ==== Save as PDF ====
plt.savefig("size_distribution_0p7.pdf")
plt.close()
