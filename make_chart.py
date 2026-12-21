import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(df["ms_per_image"], df["acc"], s=df["size_mb"] * 25,
           alpha=0.6, color="#2E75B6", edgecolors="white", linewidths=1.5)

for _, r in df.iterrows():
    ax.annotate(f'{r["model"]}\n{r["acc"]}% | {r["size_mb"]} MB',
                (r["ms_per_image"], r["acc"]),
                textcoords="offset points", xytext=(0, 30),
                ha="center", fontsize=10)

ax.set_xlim(0, 160)
ax.set_ylim(82, 89)
ax.set_xlabel("Inference time per image (ms, MacBook CPU)  ← faster")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Food-101 (10 classes): accuracy vs speed\nBubble size = model size",
             fontsize=12)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("chart.png", dpi=200)
plt.show()