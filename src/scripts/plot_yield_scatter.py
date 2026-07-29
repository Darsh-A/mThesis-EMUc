import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from parameters import ratios, elements_all, idx_use, N_use, asplund_all, IsotopeMass

# Create output directory
os.makedirs("plots/yield_plots", exist_ok=True)

# Load all yield files
yield_files = glob.glob("data/yield_mass_miho/*.dat")
print(f"Found {len(yield_files)} yield files")

# Parse yield files
yields = []
for filepath in yield_files:
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Skip comment line
    element_yields = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 2:
            element = parts[0]
            value = float(parts[1])
            element_yields[element] = value
    
    yields.append(element_yields)

print(f"Parsed {len(yields)} yield sets")

# Compute abundance ratios for each yield set
# Using same logic as constructtrainingtest.py lines 98-106
m_min = 1e-32
ratio_values = np.zeros((len(yields), len(ratios)))

for k, yield_set in enumerate(yields):
    ind = 0
    for i in range(N_use):
        elem_i = elements_all[idx_use[i]-1]
        m_1 = max([yield_set.get(elem_i, m_min), m_min])
        for j in range(i):
            elem_j = elements_all[idx_use[j]-1]
            m_2 = max([yield_set.get(elem_j, m_min), m_min])
            
            ratio_values[k, ind] = (np.log10(m_2/m_1) 
                                   - np.log10(IsotopeMass[idx_use[j]-1]/IsotopeMass[idx_use[i]-1]) 
                                   + asplund_all[idx_use[j]-1] 
                                   - asplund_all[idx_use[i]-1])
            ind += 1

print(f"Computed {len(ratios)} ratios for {len(yields)} yield sets")

# Load SVM list to get which ratio pairs were used in 2D
SVM_file = "results/SVM_lists_expo4_NSN5_Ndim2.npy"
if os.path.exists(SVM_file):
    SVM_list = np.load(SVM_file, allow_pickle=True)
    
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
        ax.scatter(x_data, y_data, c='green', marker='x', s=20, alpha=0.6, label='Yield models')
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(f'Yield Models: {x_label} vs {y_label}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"plots/yield_plots/yield_{i_plot:02d}_{x_safe}_{y_safe}.png", dpi=150)
        plt.close()
        
        if i_plot <= 5:  # Print first few
            print(f"Saved plot {i_plot}: {x_label} vs {y_label}")
    
    print(f"\nSaved {len(SVM_list)} yield plots to plots/yield_plots/")
else:
    print(f"Warning: {SVM_file} not found. Plotting first 5 ratio pairs instead.")
    
    for i in range(min(5, len(ratios)-1)):
        x_idx = i
        y_idx = i + 1
        
        x_label = str(ratios[x_idx].astype('U7'))
        y_label = str(ratios[y_idx].astype('U7'))
        
        # Sanitize labels for filename
        x_safe = x_label.replace('[', '').replace(']', '').replace('/', '_')
        y_safe = y_label.replace('[', '').replace(']', '').replace('/', '_')
        
        x_data = ratio_values[:, x_idx]
        y_data = ratio_values[:, y_idx]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(x_data, y_data, c='green', marker='x', s=20, alpha=0.6, label='Yield models')
        
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(f'Yield Models: {x_label} vs {y_label}', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"plots/yield_plots/yield_{i+1:02d}_{x_safe}_{y_safe}.png", dpi=150)
        plt.close()
        
        print(f"Saved plot {i+1}: {x_label} vs {y_label}")
    
    print(f"\nSaved 5 yield plots to plots/yield_plots/")
