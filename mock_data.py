import pandas as pd
import numpy as np

def generate_fraud_test_data(n_samples=1000):
    np.random.seed(42)
    
    # Feature 1: Issuer Reputation (0.0 to 1.0)
    issuer_rep = np.random.uniform(0.6, 0.98, n_samples)
    
    # Feature 2: Batch Size (Number of certs in one rollup)
    batch_size = np.random.randint(10, 500, n_samples)
    
    # Feature 3: Transaction Volume
    tx_volume = np.random.randint(50, 2000, n_samples)
    
    # Feature 4: Initial Risk Score (Normally low)
    risk_score = np.random.uniform(0.05, 0.2, n_samples)
    
    # Target: 0 = Valid, 1 = Fraud (Imbalanced 97/3 split)
    is_fraud = np.random.choice([0, 1], size=n_samples, p=[0.97, 0.03])
    
    df = pd.DataFrame({
        'issuer_rep': issuer_rep,
        'batch_size': batch_size,
        'tx_volume': tx_volume,
        'risk_score': risk_score,
        'is_fraud': is_fraud
    })

    # Manually adjust "Fraud" rows to be outliers so XGBoost can find them
    # Fraud usually has LOW reputation and HIGH risk/volume
    df.loc[df['is_fraud'] == 1, 'issuer_rep'] = np.random.uniform(0.1, 0.3, df[df['is_fraud'] == 1].shape[0])
    df.loc[df['is_fraud'] == 1, 'risk_score'] = np.random.uniform(0.7, 0.9, df[df['is_fraud'] == 1].shape[0])
    df.loc[df['is_fraud'] == 1, 'tx_volume'] = np.random.randint(3000, 5000, df[df['is_fraud'] == 1].shape[0])

    # Human-readable status for the charts
    df['status'] = df['is_fraud'].map({0: 'Valid', 1: 'Fraud'})
    
    df.to_csv('certificates_dataset.csv', index=False)
    print(f"Generated {n_samples} records. Fraud count: {df['is_fraud'].sum()}")

if __name__ == "__main__":
    generate_fraud_test_data()