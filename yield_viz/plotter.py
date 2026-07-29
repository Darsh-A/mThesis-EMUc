import matplotlib

matplotlib.use("TkAgg")

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class YieldPlotter:
    """Wraps a matplotlib FigureCanvasTkAgg for embedding in tkinter."""

    MARKERS = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

    def __init__(self, parent, figsize=(8, 6), dpi=100):
        self.figure = Figure(figsize=figsize, dpi=dpi)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.dataset_names = []
        self.marker_map = {}
        self.color_map = {}

    def plot(self, x_data, y_data, dataset_name, labels=None):
        """Scatter one dataset."""
        if dataset_name not in self.marker_map:
            idx = len(self.marker_map)
            self.marker_map[dataset_name] = self.MARKERS[idx % len(self.MARKERS)]
            self.color_map[dataset_name] = self.COLORS[idx % len(self.COLORS)]

        marker = self.marker_map[dataset_name]
        color = self.color_map[dataset_name]

        self.ax.scatter(x_data, y_data, marker=marker, c=color,
                        label=dataset_name, s=30, alpha=0.8, edgecolors='black',
                        linewidth=0.3)

        if labels is not None:
            for xi, yi, label in zip(x_data, y_data, labels):
                self.ax.annotate(label, (xi, yi), xytext=(4, 4),
                                 textcoords='offset points', fontsize=6, alpha=0.7)

    def set_labels(self, x_label, y_label):
        self.ax.set_xlabel(x_label, fontsize=11)
        self.ax.set_ylabel(y_label, fontsize=11)

    def update_legend(self):
        handles, labels = self.ax.get_legend_handles_labels()
        if handles:
            self.ax.legend(loc='best', fontsize=8)

    def clear(self):
        self.ax.clear()
        self.set_labels("", "")

    def redraw(self):
        self.update_legend()
        self.ax.grid(True, alpha=0.3)
        self.figure.tight_layout()
        self.canvas.draw()
