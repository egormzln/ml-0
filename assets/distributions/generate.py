# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9", "numpy>=2.0"]
# ///
"""Rebuild illustrations with: uv run assets/distributions/generate.py."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#4878cf", "#ee854a", "#6acc64"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": "#262626",
    "text.color": "#262626",
    "xtick.color": "#262626",
    "ytick.color": "#262626",
    "axes.grid": True,
    "grid.color": "#d5d5d5",
    "grid.alpha": 0.8,
    "axes.axisbelow": True,
    "savefig.dpi": 150,
})


def normal(x, mean=0, std=1):
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def density(ax, x, y, title, color=BLUE):
    ax.plot(x, y, color=color, linewidth=2.5)
    ax.fill_between(x, y, color=color, alpha=0.18)
    ax.set(title=title, xlabel="Значение", ylim=(0, None))


def save(fig, name):
    fig.savefig(OUTPUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Both examples are symmetric, but only the first is normal.
x = np.linspace(-4, 4, 1601)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
density(axes[0], x, normal(x), "Нормальное")
axes[1].plot([-4, -2, -2, 2, 2, 4], [0, 0, 0.25, 0.25, 0, 0],
             color=BLUE, linewidth=2.5)
axes[1].fill_between([-2, 2], 0.25, color=BLUE, alpha=0.18)
axes[1].set(title="Равномерное", xlabel="Значение", ylim=(0, None))
for ax in axes:
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
    ax.set(xlim=(-4, 4))
axes[0].set_ylabel("Плотность")
fig.suptitle("Симметрия: левая и правая части зеркальны")
save(fig, "01-symmetric.png")


# Shifted gamma densities have their modes at zero and opposite long tails.
x = np.linspace(-8, 8, 2401)
positive = np.maximum(x + 2, 0)
right_skew = positive ** 2 * np.exp(-positive) / 2
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, layout="constrained")
for ax, y, title, color in zip(
    axes,
    [right_skew[::-1], normal(x), right_skew],
    ["Левосторонняя\nасимметрия (−)", "Симметричное", "Правосторонняя\nасимметрия (+)"],
    [ORANGE, BLUE, GREEN],
):
    density(ax, x, y, title, color)
    ax.set(xlim=(-8, 8), xticks=[-8, -4, 0, 4, 8], ylim=(0, 0.44))
axes[0].annotate("Длинный хвост", xy=(-5, right_skew[np.argmin(abs(x - 5))]),
                 xytext=(-7.5, 0.27), fontsize=10,
                 arrowprops={"arrowstyle": "->", "color": "#555555"})
axes[2].annotate("Длинный хвост", xy=(5, right_skew[np.argmin(abs(x - 5))]),
                 xytext=(-0.5, 0.27), fontsize=10,
                 arrowprops={"arrowstyle": "->", "color": "#555555"})
axes[0].set_ylabel("Плотность")
fig.suptitle("Направление асимметрии определяют по длинному хвосту")
save(fig, "02-skewness.png")


x = np.linspace(-6, 6, 2001)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, layout="constrained")
examples = [
    (normal(x), [0], "Унимодальное\n1 пик", BLUE),
    ((normal(x, -2, 0.8) + normal(x, 2, 0.8)) / 2,
     [-2, 2], "Бимодальное\n2 пика", ORANGE),
    (sum(normal(x, mean, 0.6) for mean in [-3, 0, 3]) / 3,
     [-3, 0, 3], "Мультимодальное\n3 пика в примере", GREEN),
]
for ax, (y, peaks, title, color) in zip(axes, examples):
    density(ax, x, y, title, color)
    ax.scatter(peaks, np.interp(peaks, x, y), s=28, color=color, zorder=3)
    ax.set(xlim=(-6, 6), xticks=[-6, -3, 0, 3, 6])
axes[0].set_ylabel("Плотность")
fig.suptitle("Модальность — количество выраженных пиков")
save(fig, "03-modality.png")


# All three distributions have mean zero and variance one.
def kurtosis_examples(x):
    return [
        np.exp(-np.sqrt(2) * np.abs(x)) / np.sqrt(2),  # Laplace: excess 3.
        normal(x),  # Normal: excess 0.
        np.maximum(1 - np.abs(x) / np.sqrt(6), 0) / np.sqrt(6),  # Triangular: excess -0.6.
    ]


fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
labels = ["Лептокуртическое (Лапласа)", "Мезокуртическое (нормальное)",
          "Платикуртическое (треугольное)"]
tail_x = np.sort(np.r_[np.linspace(2, 8, 1201),
                        np.sqrt(6) - np.geomspace(1e-8, 0.1, 300)])
for ax, x in zip(axes, [np.linspace(-5, 5, 2001), tail_x]):
    for y, label, color in zip(kurtosis_examples(x), labels, [ORANGE, BLUE, GREEN]):
        # Zero density lies outside a logarithmic scale.
        plotted = np.where(y > 0, y, np.nan) if ax is axes[1] else y
        ax.plot(x, plotted, color=color, linewidth=2.3, label=label)
axes[0].set(title="Распределения целиком", xlabel="Значение", ylabel="Плотность",
            xlim=(-5, 5), ylim=(0, 0.78))
axes[1].set(title="Правые хвосты крупнее", xlabel="Значение", ylabel="Плотность (лог. шкала)",
            yscale="log", xlim=(2, 8), ylim=(1e-6, 0.12))
axes[1].annotate("Хвост заканчивается", xy=(np.sqrt(6), 5e-5), xytext=(3, 0.003),
                 fontsize=10, arrowprops={"arrowstyle": "->", "color": "#555555"})
fig.suptitle("Сравнение хвостов при одинаковых среднем и дисперсии")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=1, frameon=False, fontsize=10)
save(fig, "04-kurtosis.png")
