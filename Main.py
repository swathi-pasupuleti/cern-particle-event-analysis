import matplotlib.pyplot as plt
import os
from src.loader import load_collision_data
from src.kinematics import calculate_invariant_mass
from src.model import train_z_boson_classifier

def main():
    print("\n--- Initializing CERN Particle Collision Pipeline ---")
    
    # 1. Ingest
    df = load_collision_data()
    
    # 2. Compute Transform
    print("Computing vectorized relativistic invariant mass fields...")
    df['Calculated_Mass'] = calculate_invariant_mass(df)
    
    # 3. Model
    print("Training real-time filtering classifier...")
    model, auc_score = train_z_boson_classifier(df)
    print(f"Pipeline Training Complete. ROC-AUC Score: {auc_score:.4f}")
    
    # 4. Generate Visual Artifacts
    print("Generating mass resonance distribution plot...")
    os.makedirs("images", exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.hist(df['Calculated_Mass'], bins=200, range=(0, 120), color='crimson', histtype='stepfilled', alpha=0.8)
    plt.title("Dielectron Invariant Mass Spectrum (CMS Open Data)", fontsize=12, fontweight='bold')
    plt.xlabel("Invariant Mass [GeV]", fontsize=10)
    plt.ylabel("Events", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plot_path = os.path.join("images", "mass_spectrum.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Plot successfully saved to '{plot_path}'.")

if __name__ == "__main__":
    main()