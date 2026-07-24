import pickle
import os
import pprint

Miho18_Pickle_Folder = 'data/pickle'
Miho18_Pickle_Data = [f for f in os.listdir(Miho18_Pickle_Folder) if f.endswith('.pickle')]

def convert_pickle_to_csv(pickle_folder, pickle_file):
    with open(os.path.join(pickle_folder, pickle_file), 'rb') as f:
        df = pickle.load(f)
    df.to_csv(f'data/Miho18Yields/{pickle_file}.dat', sep='\t')

# for pickle_file in Miho18_Pickle_Data:
#     convert_pickle_to_csv(Miho18_Pickle_Folder, pickle_file)

minChi2_Folder = 'data/pop3_yields_for_monomulti'
minChi2_Data = [f for f in os.listdir(minChi2_Folder) if f.endswith('.dat')]

def combine_minChi2_data(minChi2_folder, minChi2_data):
    combined_data = []
    for data_file in minChi2_data:
        with open(os.path.join(minChi2_folder, data_file), 'r') as f:
            lines = f.readlines()
            combined_data.extend(lines[1:])  # Skip header
    with open('data/minchi2_UniqueYields.dat', 'w') as f:
        f.write(lines[0])  # Write header
        f.writelines(combined_data)

# combine_minChi2_data(minChi2_Folder, minChi2_Data)