import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import matplotlib.pyplot as plt
from parameters import ratios, elements_all, idx_use, N_use, asplund_all, IsotopeMass

def plot_pisn_yields(yield_file, output_dir, dataset_name):
    """
    Plot PISN yields for the same abundance ratios as the 2D decision boundary plots.
    
    Args:
        yield_file: Path to the TSV yield file
        output_dir: Directory to save plots
        dataset_name: Name for plot titles (e.g., 'Takahashi PISN', 'Umeda PISN')
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Read the yield file
    with open(yield_file, 'r') as f:
        header = f.readline().strip().split('\t')
        lines = f.readlines()
    
    # Determine format based on header
    if 'Model' in header:
        # Takahashi format: Model, Mass, Element, Yield
        format_type = 'takahashi'
    else:
        # Umeda format: mass, mass(he), mass(co), isotopes, value
        format_type = 'umeda'
    
    # Parse data and group by model/mass
    groups = {}
    for line in lines:
        parts = line.strip().split('\t')
        if format_type == 'takahashi':
            model, mass, element, yield_val = parts[0], parts[1], parts[2], float(parts[3])
            group_key = (model, mass)
        else:
            mass, mass_he, mass_co, isotope, value = parts[0], parts[1], parts[2], parts[3], float(parts[4])
            group_key = (mass,)
            element = isotope
            yield_val = value
        
        if group_key not in groups:
            groups[group_key] = {}
        groups[group_key][element] = yield_val
    
    # Compute abundance ratios for each group
    ratio_values = []
    group_labels = []
    
    for group_key, element_yields in groups.items():
        # Compute ratios using same logic as constructtrainingtest.py
        m_min = 1e-32
        ratios_computed = []
        
        for i in range(N_use):
            elem_i = elements_all[idx_use[i]-1]
            m_1 = max([element_yields.get(elem_i, m_min), m_min])
            
            for j in range(i):
                elem_j = elements_all[idx_use[j]-1]
                m_2 = max([element_yields.get(elem_j, m_min), m_min])
                
                ratio = (np.log10(m_2/m_1) 
                        - np.log10(IsotopeMass[idx_use[j]-1]/IsotopeMass[idx_use[i]-1]) 
                        + asplund_all[idx_use[j]-1] 
                        - asplund_all[idx_use[i]-1])
                ratios_computed.append(ratio)
        
        ratio_values.append(ratios_computed)
        group_labels.append(str(group_key))
    
    ratio_values = np.array(ratio_values)
    print(f"Computed {len(ratios)} ratios for {len(group_labels)} model(s)")
    
    # Load SVM list to get which ratio pairs were used in 2D
    SVM_file = "results/SVM_lists_expo4_NSN5_Ndim2.npy"
    if not os.path.exists(SVM_file):
        print(f"Warning: {SVM_file} not found. Cannot determine 2D ratio pairs.")
        return
    
    SVM_list = np.load(SVM_file, allow_pickle=True)
    
    # Plot each 2D ratio pair
    for i_plot, svm_item in enumerate(SVM_list, start=1):
        abundances = svm_item[2][0]  # Tuple of two ratio indices
        
        x_idx = abundances[0]
        y_idx = abundances[1]
        
        x_label = str(ratios[x_idx].astype('U7'))
        y_label = str(ratios[y_idx].astype('U7'))
        
        # Sanitize labels for filename
        x_safe = x_label.replace('[', '').replace(']', '').replace('/', '_')
        y_safe = y_label.replace('[', '').replace(']', '').replace('/', '_')
        
        x_data = ratio_values[:, x_idx]
        y_data = ratio_values[:, y_idx]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(x_data, y_data, c='red', marker='s', s=40, alpha=0.7, label=f'{dataset_name} models')
        
        # Add labels for each point
        for i, label in enumerate(group_labels):
            ax.annotate(label, (x_data[i], y_data[i]), 
                       xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(f'{dataset_name}: {x_label} vs {y_label}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/{dataset_name.lower().replace(' ', '_')}_{i_plot:02d}_{x_safe}_{y_safe}.png", dpi=150)
        plt.close()
        
        if i_plot <= 5:  # Print first few
            print(f"Saved plot {i_plot}: {x_label} vs {y_label}")
    
    print(f"\nSaved {len(SVM_list)} {dataset_name} plots to {output_dir}/")

if __name__ == "__main__":
    # Plot Takahashi PISN yields
    print("=" * 60)
    print("Plotting Takahashi PISN yields")
    print("=" * 60)
    plot_pisn_yields(
        yield_file="data/yields/takahashi_pisn_yields.tsv",
        output_dir="plots/takashi_yields",
        dataset_name="Takahashi PISN"
    )
    
    print("\n" + "=" * 60)
    print("Plotting Umeda PISN yields")
    print("=" * 60)
    plot_pisn_yields(
        yield_file="data/yields/umeda_pisn_yields.tsv",
        output_dir="plots/umeda_yields",
        dataset_name="Umeda PISN"
    )
