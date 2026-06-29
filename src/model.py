from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

def train_z_boson_classifier(df):
    """Trains a high-throughput classifier to isolate Z-Boson events."""
    # Target label: Mass peak close to the Z-boson mass (approx 80 to 100 GeV)
    df['Is_Z_Boson'] = ((df['Calculated_Mass'] >= 80) & (df['Calculated_Mass'] <= 100)).astype(int)
    
    # Features: Kinematic parameters of both particles (Momentum, position, charge)
    features = ['pt1', 'eta1', 'phi1', 'Q1', 'pt2', 'eta2', 'phi2', 'Q2']
    X = df[features]
    y = df['Is_Z_Boson']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # High-efficiency training using parallel jobs
    model = RandomForestClassifier(n_estimators=30, max_depth=6, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    
    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    
    return model, auc