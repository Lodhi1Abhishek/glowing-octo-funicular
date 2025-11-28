import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os

# Define file paths
csv_file = 'India_Landslide_Balanced_Final.csv'
model_file = 'landslide_model.pkl'

def train():
    if not os.path.exists(csv_file):
        print(f"❌ Error: {csv_file} not found. Cannot train model.")
        return

    print("🚀 Starting Training on Render...")
    
    # 1. Load Data
    df = pd.read_csv(csv_file)
    
    # 2. Prepare Features
    # Must match the columns used in app.py EXACTLY
    X = df[['rain_7day', 'elevation', 'slope', 'sand', 'silt', 'clay']]
    y = df['label']
    
    # 3. Train Model
    # n_jobs=-1 uses all CPU cores available
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X, y)
    
    # 4. Save Model
    joblib.dump(model, model_file)
    print(f"✅ Model trained and saved to {model_file} using scikit-learn version on server.")

if __name__ == "__main__":
    train()