import pickle
import os
import pprint

Miho18_Pickle_Folder = 'data/raw/pickle'
Miho18_Pickle_Data = [f for f in os.listdir(Miho18_Pickle_Folder)]

def convert_pickle_to_csv(pickle_folder, pickle_file):
    with open(os.path.join(pickle_folder, pickle_file), 'rb') as f:
        df = pickle.load(f)
    # remove the .pickle extension and add .dat
    df.to_csv(f'data/raw/pickle_Converted/{pickle_file[:-7]}.dat', sep='\t')

# for pickle_file in Miho18_Pickle_Data:
#     convert_pickle_to_csv(Miho18_Pickle_Folder, pickle_file)

# minChi2_Folder = 'data/pop3_yields_for_monomulti'
# minChi2_Data = [f for f in os.listdir(minChi2_Folder) if f.endswith('.dat')]

# def combine_minChi2_data(minChi2_folder, minChi2_data):
#     combined_data = []
#     for data_file in minChi2_data:
#         with open(os.path.join(minChi2_folder, data_file), 'r') as f:
#             lines = f.readlines()
#             combined_data.extend(lines[1:])
#     with open('data/minchi2_UniqueYields.dat', 'w') as f:
#         f.write(lines[0])
#         f.writelines(combined_data)

# combine_minChi2_data(minChi2_Folder, minChi2_Data)

# func to convert comma separated values to tab separated values
def convert_csv_to_tab(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()
    with open(output_file, 'w') as f:
        for line in lines:
            f.write(line.replace(',', '\t'))

# convert_csv_to_tab('data/minchi2_UniqueYields.dat', 'data/minchi2_UniqueYields_tab.dat')


def generate_yield_files(miho_folder='data/raw/Miho18', output_folder='data/yield_mass_miho',
                         chi2_file='data/minchi2_UniqueYields.dat', chi2_threshold=15.1):
    import numpy as np

    # Isotope-to-element mapping: element -> list of column names
    isotope_groups = {
        'H':  ['h1', 'h2'],
        'He': ['he3', 'he4'],
        'Li': ['li6', 'li7'],
        'Be': ['be9'],
        'B':  ['b10', 'b11'],
        'C':  ['c12', 'c13'],
        'N':  ['n14', 'n15'],
        'O':  ['o16', 'o17', 'o18'],
        'F':  ['f19'],
        'Ne': ['ne20', 'ne21', 'ne22'],
        'Na': ['na23'],
        'Mg': ['mg24', 'mg25', 'mg26'],
        'Al': ['al26', 'al27'],
        'Si': ['si28', 'si29', 'si30'],
        'P':  ['p31'],
        'S':  ['s32', 's33', 's34', 's36'],
        'Cl': ['cl35', 'cl37'],
        'Ar': ['ar36', 'ar38', 'ar40'],
        'K':  ['k39', 'k40', 'k41'],
        'Ca': ['ca40', 'ca42', 'ca43', 'ca44', 'ca46', 'ca48'],
        'Sc': ['sc45'],
        'Ti': ['ti46', 'ti47', 'ti48', 'ti49', 'ti50'],
        'V':  ['v50', 'v51'],
        'Cr': ['cr50', 'cr52', 'cr53', 'cr54'],
        'Mn': ['mn55'],
        'Fe': ['fe54', 'fe56', 'fe57', 'fe58'],
        'Co': ['co59'],
        'Ni': ['ni58', 'ni60', 'ni61', 'ni62', 'ni64'],
        'Cu': ['cu63', 'cu65'],
        'Zn': ['zn64', 'zn66', 'zn67', 'zn68', 'zn70'],
        'Ga': ['ga69', 'ga71'],
        'Ge': ['ge70', 'ge72', 'ge73', 'ge74'],
    }
    elements = list(isotope_groups.keys())

    os.makedirs(output_folder, exist_ok=True)

    # Load chi2 filter: only keep combos with chi2dof_mean < threshold
    print(f"Loading chi2 filter from {chi2_file} (threshold < {chi2_threshold})")
    chi2_data = np.genfromtxt(chi2_file, delimiter='\t', skip_header=1)
    # Columns: Mass, Energy, Mmix, fej, chi2dof_min, chi2dof_sum, chi2dof_mean, ...
    valid_combos = set()
    for row in chi2_data:
        if row[6] < chi2_threshold:  # chi2dof_mean is column 6
            M_chi = int(row[0])
            E_chi = row[1]
            Mmix_chi = row[2]
            fej_chi = row[3]
            valid_combos.add((M_chi, E_chi, Mmix_chi, fej_chi))
    print(f"Found {len(valid_combos)} valid (M, E, Mmix, fej) combinations passing chi2 filter")

    raw_files = [f for f in os.listdir(miho_folder) if f.endswith('.dat') and not f.startswith('Natoms')]
    print(f"Processing {len(raw_files)} raw yield files from {miho_folder}/")

    total_written = 0
    total_skipped = 0
    for raw_file in sorted(raw_files):
        filepath = os.path.join(miho_folder, raw_file)
        # Parse header to get column names
        with open(filepath, 'r') as f:
            header_line = f.readline()

        # Build column index map: col_name -> index
        # Don't strip - preserve leading tab to match data column indices
        header = header_line.rstrip('\n').split('\t')
        col_map = {}
        for i, name in enumerate(header):
            if name:
                col_map[name] = i

        data = np.genfromtxt(filepath, delimiter='\t', skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)

        # Extract mass and energy from first row
        M = int(data[0, col_map['mass']])
        E = data[0, col_map['energy']]

        # Group rows by (Mout, lfej)
        mout_col = col_map['Mout']
        lfej_col = col_map['lfej']

        combos = {}
        for row in data:
            key = (row[mout_col], row[lfej_col])
            if key not in combos:
                combos[key] = row
            # Each (Mout, lfej) should be unique per file

        # Generate one output file per combo (only if it passes chi2 filter)
        for (Mmix, fej), row in combos.items():
            # Check if this combo passes the chi2 filter
            if (M, E, Mmix, fej) not in valid_combos:
                total_skipped += 1
                continue

            # Build output filename matching glob: *{M}*{E}*Mout{Mmix}*{fej}*.dat
            # Use str() to match convert_Ishigaki.py format (keeps decimals like "1.0")
            E_str = str(E)
            Mmix_str = str(Mmix)
            fej_str = str(fej)
            out_name = f"M{M:03d}E{E_str}_Mout{Mmix_str}_fej{fej_str}.dat"
            out_path = os.path.join(output_folder, out_name)

            with open(out_path, 'w') as out_f:
                out_f.write(f"# Yields for M={M}, E={E}, Mmix={Mmix}, fej={fej}\n")
                for elem in elements:
                    # Sum isotope yields for this element
                    total = 0.0
                    for iso in isotope_groups[elem]:
                        if iso in col_map:
                            total += row[col_map[iso]]

                    # Format: element name left-padded, yield at position 83-93
                    val_str = f"{total:10.4e}"
                    line = f"{elem:<83s}{val_str}\n"
                    out_f.write(line)

            total_written += 1

    print(f"Generated {total_written} yield files in {output_folder}/")
    print(f"Skipped {total_skipped} combinations (chi2 mean >= {chi2_threshold})")

generate_yield_files()