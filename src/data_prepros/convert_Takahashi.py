import os
import re
import glob

def parse_element(latex_str):
    """Convert LaTeX element notation to plain text.
    
    Examples:
        $^{12}$C  -> 12C
        $^{16}$O  -> 16O
        $^{}$p    -> p
        $^{}$d    -> d
    """
    # Remove $ signs
    s = latex_str.replace('$', '')
    # Extract isotope number if present
    match = re.match(r'\^\{(\d*)\}(\w+)', s)
    if match:
        mass_num = match.group(1)
        element = match.group(2)
        if mass_num:
            return f"{mass_num}{element}"
        else:
            return element
    return s

def convert_takahashi_to_tsv():
    """Convert all Takahashi PISN yield files to a single TSV file."""
    
    input_dir = "data/raw/Takahashi_PISN"
    output_file = "data/yields/takahashi_pisn_yields.tsv"
    
    # Find all .txt files
    files = sorted(glob.glob(os.path.join(input_dir, "*.txt")))
    
    print(f"Found {len(files)} files to process")
    
    all_data = []
    
    for filepath in files:
        filename = os.path.basename(filepath)
        print(f"Processing {filename}...")
        
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Find where data starts (after the dashed line following "Note (1)")
        data_start = 0
        for i, line in enumerate(lines):
            if line.startswith('---') and i > 15:  # Second dashed line
                data_start = i + 1
                break
        
        # Parse data lines
        for line in lines[data_start:]:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            
            # Fixed-width format based on actual positions:
            # Model: 0-1, Mass: 3-5, Element: 7-16, Yield: 17-26
            if len(line) < 26:
                continue
                
            model = line[0:2].strip()
            mass = line[3:6].strip()
            element_latex = line[7:17].strip()
            yield_val = line[17:27].strip()
            
            # Skip if not valid data
            if not model or not mass or not yield_val:
                continue
            
            # Convert element to plain text
            element = parse_element(element_latex)
            
            all_data.append({
                'Model': model,
                'Mass': mass,
                'Element': element,
                'Yield': yield_val
            })
    
    print(f"\nTotal records: {len(all_data)}")
    
    # Write TSV file
    with open(output_file, 'w') as f:
        # Header
        f.write("Model\tMass\tElement\tYield\n")
        
        # Data
        for row in all_data:
            f.write(f"{row['Model']}\t{row['Mass']}\t{row['Element']}\t{row['Yield']}\n")
    
    print(f"Written to {output_file}")
    
    # Print summary
    models = set(row['Model'] for row in all_data)
    masses = set(row['Mass'] for row in all_data)
    elements = set(row['Element'] for row in all_data)
    
    print(f"\nSummary:")
    print(f"  Models: {sorted(models)}")
    print(f"  Masses: {sorted(masses, key=int)}")
    print(f"  Elements: {len(elements)} unique")

if __name__ == "__main__":
    convert_takahashi_to_tsv()
