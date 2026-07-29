import sys
import os
import tkinter as tk
from tkinter import ttk

import numpy as np

from parameters import elements_all, asplund_all, IsotopeMass, idx_use, N_use
from yield_viz.data_loaders import load_ishigaki_yields, load_takahashi_yields, load_umeda_pisn_yields, load_umeda_sn_yields
from yield_viz.plotter import YieldPlotter

ELEMENT_NAMES = [elements_all[i - 1] for i in idx_use]
ELEMENT_INDEX_MAP = {name: i - 1 for i, name in zip(idx_use, ELEMENT_NAMES)}

M_MIN = 1e-32
MAX_LABEL_POINTS = 300  # don't annotate if more points than this


def compute_ratio(entries, elem_num, elem_den):
    """
    Compute [elem_num/elem_den] abundance ratios for a list of YieldEntry dicts.
    Uses the exact formula from parameters.py / plot_yield_scatter.py.
    """
    i_idx = ELEMENT_INDEX_MAP.get(elem_den)
    j_idx = ELEMENT_INDEX_MAP.get(elem_num)
    if i_idx is None or j_idx is None:
        return [np.nan] * len(entries)

    result = np.zeros(len(entries))
    for k, entry in enumerate(entries):
        yields = entry["yields"]
        m_den = max(yields.get(elem_den, M_MIN), M_MIN)
        m_num = max(yields.get(elem_num, M_MIN), M_MIN)
        result[k] = (np.log10(m_num / m_den)
                     - np.log10(IsotopeMass[j_idx] / IsotopeMass[i_idx])
                     + asplund_all[j_idx]
                     - asplund_all[i_idx])
    return result


class YieldVizApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Yield Visualizer")
        self.geometry("1200x750")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.datasets = {}
        self._dataset_visible = {}  # name -> tk.BooleanVar
        self.x_elem1 = tk.StringVar(value="C")
        self.x_elem2 = tk.StringVar(value="Mg")
        self.y_elem1 = tk.StringVar(value="Ca")
        self.y_elem2 = tk.StringVar(value="Fe")

        self.filter_mass_min = tk.DoubleVar(value=0)
        self.filter_mass_max = tk.DoubleVar(value=1000)
        self.filter_energy_min = tk.DoubleVar(value=0)
        self.filter_energy_max = tk.DoubleVar(value=1000)
        self.filter_max_points = tk.IntVar(value=1000)

        self._build_layout()
        self._load_default()

    def _build_layout(self):
        # Menu bar
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Reload Ishigaki", command=self._load_ishigaki)
        file_menu.add_command(label="Load Takahashi PISN", command=self._load_takahashi)
        file_menu.add_command(label="Load Umeda PISN", command=self._load_umeda_pisn)
        file_menu.add_command(label="Load Umeda SN", command=self._load_umeda_sn)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="Dataset", menu=file_menu)
        self.config(menu=menubar)

        # PanedWindow for left/right split
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        # --- Left control panel ---
        left = ttk.Frame(paned, width=280)
        paned.add(left, weight=0)

        # Dataset section
        ds_frame = ttk.LabelFrame(left, text="Datasets", padding=(8, 4))
        ds_frame.pack(fill=tk.X, padx=8, pady=(8, 4))

        self._ds_check_frame = ttk.Frame(ds_frame)
        self._ds_check_frame.pack(fill=tk.X, pady=(4, 2))

        self._status_label = ttk.Label(ds_frame, text="", foreground="gray")
        self._status_label.pack(anchor='w', pady=(2, 0))

        # Axis controls
        axis_frame = ttk.LabelFrame(left, text="Axes", padding=(8, 4))
        axis_frame.pack(fill=tk.X, padx=8, pady=(4, 4))

        # X-axis
        ttk.Label(axis_frame, text="X-axis ratio [elem1/elem2]", font=('', 9, 'bold')).pack(anchor='w')
        x_row = ttk.Frame(axis_frame)
        x_row.pack(fill=tk.X, pady=(2, 6))
        ttk.Label(x_row, text="elem1:").pack(side=tk.LEFT, padx=(0, 4))
        self.x_elem1_cb = ttk.Combobox(x_row, textvariable=self.x_elem1,
                                        values=ELEMENT_NAMES, state="readonly", width=5)
        self.x_elem1_cb.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(x_row, text="elem2:").pack(side=tk.LEFT, padx=(0, 4))
        self.x_elem2_cb = ttk.Combobox(x_row, textvariable=self.x_elem2,
                                        values=ELEMENT_NAMES, state="readonly", width=5)
        self.x_elem2_cb.pack(side=tk.LEFT)
        self.x_elem1_cb.bind('<<ComboboxSelected>>', lambda e: self.refresh_plot())
        self.x_elem2_cb.bind('<<ComboboxSelected>>', lambda e: self.refresh_plot())

        # Y-axis
        ttk.Label(axis_frame, text="Y-axis ratio [elem1/elem2]", font=('', 9, 'bold')).pack(anchor='w')
        y_row = ttk.Frame(axis_frame)
        y_row.pack(fill=tk.X, pady=(2, 6))
        ttk.Label(y_row, text="elem1:").pack(side=tk.LEFT, padx=(0, 4))
        self.y_elem1_cb = ttk.Combobox(y_row, textvariable=self.y_elem1,
                                        values=ELEMENT_NAMES, state="readonly", width=5)
        self.y_elem1_cb.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(y_row, text="elem2:").pack(side=tk.LEFT, padx=(0, 4))
        self.y_elem2_cb = ttk.Combobox(y_row, textvariable=self.y_elem2,
                                        values=ELEMENT_NAMES, state="readonly", width=5)
        self.y_elem2_cb.pack(side=tk.LEFT)
        self.y_elem1_cb.bind('<<ComboboxSelected>>', lambda e: self.refresh_plot())
        self.y_elem2_cb.bind('<<ComboboxSelected>>', lambda e: self.refresh_plot())

        # Filters
        filt_frame = ttk.LabelFrame(left, text="Filters", padding=(8, 4))
        filt_frame.pack(fill=tk.X, padx=8, pady=(4, 4))

        ttk.Label(filt_frame, text="Mass range:").pack(anchor='w')
        mass_row = ttk.Frame(filt_frame)
        mass_row.pack(fill=tk.X, pady=(2, 4))
        self.mass_min_entry = ttk.Entry(mass_row, textvariable=self.filter_mass_min, width=7)
        self.mass_min_entry.pack(side=tk.LEFT)
        ttk.Label(mass_row, text=" – ").pack(side=tk.LEFT)
        self.mass_max_entry = ttk.Entry(mass_row, textvariable=self.filter_mass_max, width=7)
        self.mass_max_entry.pack(side=tk.LEFT)

        ttk.Label(filt_frame, text="Energy range:").pack(anchor='w')
        energy_row = ttk.Frame(filt_frame)
        energy_row.pack(fill=tk.X, pady=(2, 4))
        self.energy_min_entry = ttk.Entry(energy_row, textvariable=self.filter_energy_min, width=7)
        self.energy_min_entry.pack(side=tk.LEFT)
        ttk.Label(energy_row, text=" – ").pack(side=tk.LEFT)
        self.energy_max_entry = ttk.Entry(energy_row, textvariable=self.filter_energy_max, width=7)
        self.energy_max_entry.pack(side=tk.LEFT)

        ttk.Label(filt_frame, text="Max points:").pack(anchor='w')
        points_row = ttk.Frame(filt_frame)
        points_row.pack(fill=tk.X, pady=(2, 4))
        self.points_entry = ttk.Entry(points_row, textvariable=self.filter_max_points, width=7)
        self.points_entry.pack(side=tk.LEFT)
        ttk.Label(points_row, text=" (evenly sampled across files)").pack(side=tk.LEFT, padx=(4, 0))

        ttk.Button(filt_frame, text="Apply Filters", command=self.refresh_plot).pack(pady=(4, 2))

        # --- Right plot panel ---
        right = ttk.Frame(paned)
        paned.add(right, weight=1)
        self.plotter = YieldPlotter(right)
        self.plotter.widget.pack(fill=tk.BOTH, expand=True)

    def _load_default(self):
        self.after(100, self._load_ishigaki)

    def _load_ishigaki(self):
        self._set_status("Loading Ishigaki...")
        self.update_idletasks()
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "Miho18")
        entries = load_ishigaki_yields(data_dir)
        self.datasets["Ishigaki"] = entries
        self._rebuild_dataset_checkboxes()
        self._update_filter_bounds()
        self.refresh_plot()
        self._set_status("")

    def _load_takahashi(self):
        self._set_status("Loading Takahashi...")
        self.update_idletasks()
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "Takahashi_PISN")
        entries = load_takahashi_yields(data_dir)
        self.datasets["Takahashi"] = entries
        self._rebuild_dataset_checkboxes()
        self._update_filter_bounds()
        self.refresh_plot()
        self._set_status("")

    def _load_umeda_pisn(self):
        self._set_status("Loading Umeda PISN...")
        self.update_idletasks()
        filepath = os.path.join(os.path.dirname(__file__), "..", "data", "yields", "umeda_pisn_yields.tsv")
        entries = load_umeda_pisn_yields(filepath)
        self.datasets["Umeda PISN"] = entries
        self._rebuild_dataset_checkboxes()
        self._update_filter_bounds()
        self.refresh_plot()
        self._set_status("")

    def _load_umeda_sn(self):
        self._set_status("Loading Umeda SN...")
        self.update_idletasks()
        filepath = os.path.join(os.path.dirname(__file__), "..", "data", "yields", "umeda_sn_yields.tsv")
        entries = load_umeda_sn_yields(filepath)
        self.datasets["Umeda SN"] = entries
        self._rebuild_dataset_checkboxes()
        self._update_filter_bounds()
        self.refresh_plot()
        self._set_status("")

    def _set_status(self, text):
        self._status_label.config(text=text)

    def _rebuild_dataset_checkboxes(self):
        for widget in self._ds_check_frame.winfo_children():
            widget.destroy()

        for name in self.datasets:
            if name not in self._dataset_visible:
                self._dataset_visible[name] = tk.BooleanVar(value=True)
            cb = ttk.Checkbutton(self._ds_check_frame, text=f"{name} ({len(self.datasets[name])} pts)",
                                 variable=self._dataset_visible[name],
                                 command=self.refresh_plot)
            cb.pack(anchor='w')

    def _update_filter_bounds(self):
        """Set filter ranges based on loaded data."""
        all_params = []
        for entries in self.datasets.values():
            for e in entries:
                all_params.append(e["params"])

        if all_params:
            masses = [p.get("mass", 0) for p in all_params if "mass" in p]
            if masses:
                self.filter_mass_min.set(min(masses))
                self.filter_mass_max.set(max(masses))

            energies = [p.get("energy", 0) for p in all_params if "energy" in p]
            if energies:
                self.filter_energy_min.set(min(energies))
                self.filter_energy_max.set(max(energies))

    def _apply_filters(self, entries):
        mass_min = self.filter_mass_min.get()
        mass_max = self.filter_mass_max.get()
        energy_min = self.filter_energy_min.get()
        energy_max = self.filter_energy_max.get()
        max_points = self.filter_max_points.get()

        filtered = []
        for e in entries:
            p = e["params"]
            mass = p.get("mass")
            energy = p.get("energy")

            if mass is not None and (mass < mass_min or mass > mass_max):
                continue
            if energy is not None and (energy < energy_min or energy > energy_max):
                continue

            filtered.append(e)

        if max_points > 0 and len(filtered) > max_points:
            # Group by filename-derived key (label prefix) for even sampling
            rng = np.random.RandomState(42)
            groups = {}
            for e in filtered:
                key = e["label"].split(" ")[0]  # e.g. "M=11" from "M=11 E=0.50"
                groups.setdefault(key, []).append(e)

            n_groups = len(groups)
            per_group = max(1, max_points // n_groups)
            sampled = []
            for group_entries in groups.values():
                if len(group_entries) <= per_group:
                    sampled.extend(group_entries)
                else:
                    indices = rng.choice(len(group_entries), per_group, replace=False)
                    sampled.extend([group_entries[i] for i in indices])

            # Trim to exact max_points
            if len(sampled) > max_points:
                indices = rng.choice(len(sampled), max_points, replace=False)
                sampled = [sampled[i] for i in indices]

            filtered = sampled

        return filtered

    def refresh_plot(self):
        self.plotter.clear()

        x_num = self.x_elem1.get()
        x_den = self.x_elem2.get()
        y_num = self.y_elem1.get()
        y_den = self.y_elem2.get()

        x_label = f"[{x_num}/{x_den}]"
        y_label = f"[{y_num}/{y_den}]"

        if not x_num or not x_den or not y_num or not y_den:
            return

        total_plotted = 0
        for name, entries in self.datasets.items():
            if not self._dataset_visible.get(name, tk.BooleanVar(value=True)).get():
                continue

            filtered = self._apply_filters(entries)
            if not filtered:
                continue

            x_vals = compute_ratio(filtered, x_num, x_den)
            y_vals = compute_ratio(filtered, y_num, y_den)

            labels = [e["label"] for e in filtered] if len(filtered) <= MAX_LABEL_POINTS else None
            self.plotter.plot(x_vals, y_vals, name, labels=labels)
            total_plotted += len(filtered)

        self.plotter.set_labels(x_label, y_label)
        self.plotter.redraw()
        self._set_status(f"Showing {total_plotted} points" if self.datasets else "")

    def _on_close(self):
        self.destroy()
        self.quit()
