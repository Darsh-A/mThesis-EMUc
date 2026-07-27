import numpy as np
from src.SVM_utilities import get_rand_abundances
list_2d = get_rand_abundances(Ndim=2)
np.save("data/abundance_list_EMP_2D_v1.npy", np.array(list_2d, dtype=object))