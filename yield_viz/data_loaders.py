import glob
import os
import re


def _isotope_to_element(name):
    """Extract element symbol from isotope name. e.g. 'c12' -> 'C', '$^{12}$C' -> 'C'."""
    name = name.strip()
    # Strip LaTeX formatting: $^{12}$C -> C, $^{}$p -> p
    name = name.replace('$', '').replace('{', '').replace('}', '').replace('^', '')
    # Strip leading digits (mass number): '12C' -> 'C'
    name = name.lstrip('0123456789')
    name = name.lower()
    match = re.match(r'([a-z]+)', name)
    if not match:
        return name
    symbol = match.group(1)
    # Map single-letter codes: p=H, d=H
    if symbol in ('p', 'd'):
        return 'H'
    return symbol.capitalize()


def load_ishigaki_yields(data_dir="data/raw/Miho18"):
    """
    Load Ishigaki+18 yield files (M*_fort.10.dat, skipping Natoms_*).

    Returns list of YieldEntry dicts:
        {
            "label": "M=11 E=0.5",
            "params": {"mass": 11.0, "energy": 0.5, "Mcut": 1.34, "MCO": 1.75, "Mout": 0.0, "lfej": 0.0},
            "yields": {"C": 0.055, "Mg": 0.029, ...}
        }
    """
    pattern = os.path.join(data_dir, "M*_fort.10.dat")
    files = sorted(glob.glob(pattern))

    entries = []
    for filepath in files:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        if len(lines) < 2:
            continue

        header_line = lines[0].strip()
        isotope_names = header_line.split('\t')

        # Header: col0=index(empty), cols1-6=params(mass,energy,Mcut,MCO,Mout,lfej), col7+=isotopes
        iso_names = isotope_names[7:]
        # Pre-map isotope names to elements once per file
        elem_names = [_isotope_to_element(name) for name in iso_names]

        for line in lines[1:]:
            parts = line.strip().split('\t')
            if len(parts) < 7 + len(iso_names):
                continue

            param_vals = [float(p) for p in parts[1:7]]
            yield_vals = [float(v) for v in parts[7:]]

            mass, energy, mcut, mco, mout, lfej = param_vals

            element_yields = {}
            for elem, iso_val in zip(elem_names, yield_vals):
                element_yields[elem] = element_yields.get(elem, 0.0) + iso_val

            entries.append({
                "label": f"M={mass:.0f} E={energy:.2f}",
                "params": {"mass": mass, "energy": energy, "Mcut": mcut, "MCO": mco, "Mout": mout, "lfej": lfej},
                "yields": element_yields,
            })

    return entries


def load_umeda_pisn_yields(filepath="data/yields/umeda_pisn_yields.tsv"):
    """
    Load Umeda+19 PISN yields from TSV.
    Columns: mass, mass(he), mass(co), isotopes, value

    Returns list of YieldEntry dicts, grouped by model.
    """
    groups = {}
    with open(filepath, 'r') as f:
        header = f.readline()
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) < 5:
            continue
        mass = float(parts[0])
        mass_he = float(parts[1])
        mass_co = float(parts[2])
        isotope = parts[3]
        value = float(parts[4])

        key = (mass, mass_he, mass_co)
        if key not in groups:
            groups[key] = {"yields": {}}
        elem = _isotope_to_element(isotope)
        groups[key]["yields"][elem] = groups[key]["yields"].get(elem, 0.0) + value

    entries = []
    for (mass, mass_he, mass_co), data in groups.items():
        entries.append({
            "label": f"M={mass:.0f} He={mass_he:.0f}",
            "params": {"mass": mass, "mass_he": mass_he, "mass_co": mass_co},
            "yields": data["yields"],
        })

    return entries


def load_umeda_sn_yields(filepath="data/yields/umeda_sn_yields.tsv"):
    """
    Load Umeda+19 CCSN yields from TSV.
    Columns: mass, E51, Mcut_i, Mcut_Si, Mcut_f, O_Fe, Zn_Fe, isotopes, value

    Returns list of YieldEntry dicts, grouped by model.
    """
    groups = {}
    with open(filepath, 'r') as f:
        header = f.readline()
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split('\t')
        if len(parts) < 9:
            continue
        mass = float(parts[0])
        energy = float(parts[1])
        mcut_i = float(parts[2])
        mcut_si = float(parts[3])
        mcut_f = float(parts[4])
        o_fe = float(parts[5])
        zn_fe = float(parts[6])
        isotope = parts[7]
        value = float(parts[8])

        key = (mass, energy, mcut_i, mcut_si, mcut_f, o_fe, zn_fe)
        if key not in groups:
            groups[key] = {"yields": {}}
        elem = _isotope_to_element(isotope)
        groups[key]["yields"][elem] = groups[key]["yields"].get(elem, 0.0) + value

    entries = []
    for (mass, energy, mcut_i, mcut_si, mcut_f, o_fe, zn_fe), data in groups.items():
        entries.append({
            "label": f"M={mass:.0f} E={energy:.2f}",
            "params": {"mass": mass, "energy": energy,
                       "Mcut_i": mcut_i, "Mcut_Si": mcut_si, "Mcut_f": mcut_f,
                       "O_Fe": o_fe, "Zn_Fe": zn_fe},
            "yields": data["yields"],
        })

    return entries


def load_takahashi_yields(data_dir="data/raw/Takahashi_PISN"):
    """
    Load Takahashi+19 PISN yield files from CDS/MRT fixed-width format.
    Each file is a single model with mass and rotation type.

    Returns list of YieldEntry dicts.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.txt")))
    entries = []

    for filepath in files:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        # Extract model type and mass from filename: e.g. nr280.txt -> NR, 280
        basename = os.path.splitext(os.path.basename(filepath))[0]
        model_type = basename[:2].upper()
        mass = int(basename[2:])

        element_yields = {}
        for line in lines:
            if line.startswith('NR ') or line.startswith('NM ') or line.startswith('MR '):
                parts = line.split()
                if len(parts) >= 4:
                    isotope_name = parts[2]
                    elem = _isotope_to_element(isotope_name.replace('$', ''))
                    try:
                        yield_val = float(parts[3])
                    except ValueError:
                        continue
                    element_yields[elem] = element_yields.get(elem, 0.0) + yield_val

        if element_yields:
            entries.append({
                "label": f"{model_type} M={mass}",
                "params": {"mass": mass, "model_type": model_type},
                "yields": element_yields,
            })

    return entries
