"""Hiển thị nhiều ảnh dạng lưới."""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .processing.pixels import bgr_to_rgb


def grid(items: list[tuple[str, np.ndarray]], ncols: int = 2) -> Figure:
    """items = [(tiêu đề, ảnh BGR hoặc ảnh xám), ...]."""
    if not items or ncols < 1:
        raise ValueError("items không được rỗng và ncols >= 1")
    nrows = math.ceil(len(items) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, img) in zip(axes.flat, items):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(bgr_to_rgb(img))
        ax.set_title(title)
    fig.tight_layout()
    return fig
