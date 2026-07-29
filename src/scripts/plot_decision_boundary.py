import numpy as np
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure
from src.SVM_utilities import plot_DecisionBoundary_2D, load_data
from parameters import expo, NSNe, Ndim, ratios

# Load saved SVM
SVM_file = f"results/SVM_lists_expo{expo}_NSN{NSNe}_Ndim{Ndim}.npy"
SVM_list = np.load(SVM_file, allow_pickle=True)

# Load training data
data_train = load_data("Train", NSNe)

# Combine all training data
data = data_train[0]
classes_train = np.ones(len(data))
for i in range(1, NSNe):
    data = np.vstack((data, data_train[i]))
    classes_train = np.append(classes_train, np.full(len(data_train[i]), 2))

# Plot all decision boundaries
for i_plot, svm_item in enumerate(SVM_list, start=1):
    clf = svm_item[0]
    abundances = svm_item[2][0]  # Tuple of feature indices

    print(f"[{i_plot}/{len(SVM_list)}] {ratios[abundances[0]]} vs {ratios[abundances[1]]}")

    data_now = data[:, abundances]

    figure(num=None, figsize=(5, 3), dpi=200, facecolor='w', edgecolor='k')
    plot_DecisionBoundary_2D(clf)
    plt.scatter(data_now[classes_train == 1, 0], data_now[classes_train == 1, 1],
                marker='o', facecolors='none', edgecolors="orange",
                label="mono-enriched", s=8)
    plt.scatter(data_now[classes_train == 2, 0], data_now[classes_train == 2, 1],
                marker='^', facecolors='none', edgecolors="blue",
                label="multi-enriched", s=8)
    plt.xlabel(ratios[abundances[0]].astype('U7'))
    plt.ylabel(ratios[abundances[1]].astype('U7'))
    plt.tight_layout()
    plt.legend()
    plt.savefig(f"plots/DecisionBoundary/DecisionBoundary_{i_plot}.png")
    plt.close()

print(f"Done. Saved {len(SVM_list)} plots to plots/DecisionBoundary/")
