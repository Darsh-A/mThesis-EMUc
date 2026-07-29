import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from src.SVM_utilities import load_data
from parameters import NSNe, ratios

# Load training data
data_train = load_data("Train", NSNe)

# Combine all training data
data = data_train[0]
classes_train = np.ones(len(data))
for i in range(1, NSNe):
    data = np.vstack((data, data_train[i]))
    classes_train = np.append(classes_train, np.full(len(data_train[i]), 2))

# Find indices for [C/Mg], [O/Mg], [Ca/Fe]
target_ratios = ['[C/Al]', '[O/Mg]', '[Ca/Fe]']
indices = []
for target in target_ratios:
    target_bytes = target.encode('utf-8')
    for i, r in enumerate(ratios):
        if r == target_bytes:
            indices.append(i)
            print(f"{target} -> index {i}")
            break
    else:
        print(f"WARNING: {target} not found in ratios array")

if len(indices) != 3:
    print("Error: Could not find all three ratios")
    exit(1)

# Extract the three features
x_data = data[:, indices[0]]
y_data = data[:, indices[1]]
z_data = data[:, indices[2]]

# Create 3D scatter plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot mono-enriched (class 1)
mask_mono = classes_train == 1
ax.scatter(x_data[mask_mono], y_data[mask_mono], z_data[mask_mono],
           c='orange', marker='o', s=8, alpha=0.6, label='mono-enriched')

# Plot multi-enriched (class 2)
mask_multi = classes_train == 2
ax.scatter(x_data[mask_multi], y_data[mask_multi], z_data[mask_multi],
           c='blue', marker='^', s=8, alpha=0.6, label='multi-enriched')

ax.set_xlabel(target_ratios[0])
ax.set_ylabel(target_ratios[1])
ax.set_zlabel(target_ratios[2])
ax.legend()
plt.tight_layout()
plt.show()
