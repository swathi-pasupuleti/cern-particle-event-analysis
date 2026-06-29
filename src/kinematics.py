import numpy as np

def calculate_invariant_mass(df):
    """
    Computes the relativistic invariant mass for dielectron decay states
    using highly optimized NumPy vectorization.
    """
    E_tot = df['E1'] + df['E2']
    px_tot = df['px1'] + df['px2']
    py_tot = df['py1'] + df['py2']
    pz_tot = df['pz1'] + df['pz2']
    
    # M = sqrt(E^2 - p^2)
    momentum_squared = px_tot**2 + py_tot**2 + pz_tot**2
    
    # Clip to avoid tiny negative floating point numbers before sqrt
    mass_squared = np.clip(E_tot**2 - momentum_squared, 0, None)
    return np.sqrt(mass_squared)