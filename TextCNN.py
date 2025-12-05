import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ArrowStyle

plt.figure(figsize=(10,5))
ax = plt.gca()
ax.axis("off")

# Helper function
def add_box(x, y, text, width=0.18, height=0.12, fc="lightgray"):
    box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.3",
                         linewidth=1.5, edgecolor="black", facecolor=fc)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text, ha="center", va="center", fontsize=11)

def add_arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=2))

# ---- Layout ----
add_box(0.05, 0.45, "Input Text")

add_arrow(0.15, 0.50, 0.25, 0.50)

add_box(0.25, 0.45, "Embedding\nMatrix")

add_arrow(0.37, 0.50, 0.47, 0.65)
add_arrow(0.37, 0.50, 0.47, 0.50)
add_arrow(0.37, 0.50, 0.47, 0.35)

add_box(0.47, 0.58, "Conv-3", fc="#d0e8ff")
add_box(0.47, 0.45, "Conv-4", fc="#d0e8ff")
add_box(0.47, 0.32, "Conv-5", fc="#d0e8ff")

add_arrow(0.62, 0.50, 0.72, 0.50)

add_box(0.72, 0.45, "Max Pooling\n+ Concatenate", width=0.22)

add_arrow(0.94, 0.50, 1.04, 0.50)

ax.text(1.06, 0.50, "Softmax\nOutput", ha="left", va="center", fontsize=12)

plt.xlim(0, 1.2)
plt.ylim(0.1, 0.9)
plt.tight_layout()
plt.savefig("textcnn_fixed.png", dpi=300)
plt.show()
