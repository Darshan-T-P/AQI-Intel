import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def create_labels(df):
    """
    Create a burn risk label:
    0 = low burn risk
    1 = high burn risk
    Using confidence score > 80 OR FRP > 50 as 'High Risk'
    """
    print("Creating labels...")
    
    conditions = []
    if 'confidence' in df.columns:
        conditions.append(df['confidence'] > 80)
    if 'frp' in df.columns:
        conditions.append(df['frp'] > 50)
        
    if conditions:
        # If any condition is met, mark as 1
        df['burn_risk'] = np.logical_or.reduce(conditions).astype(int)
    else:
        # Fallback if neither exists
        df['burn_risk'] = (df['brightness'] > df['brightness'].median()).astype(int)
        
    return df

def train_and_evaluate(X, y):
    """
    Train multiple models:
    - Random Forest
    - XGBoost
    - Gradient Boosting
    Split 80/20.
    """
    print("Splitting dataset 80/20...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, early_stopping_rounds=10),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    
    results = []
    best_model = None
    best_auc = 0
    best_model_name = ""
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        if name == 'XGBoost':
            model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
            model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        else:
            model.fit(X_train, y_train)
            
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        
        results.append({
            'Model': name, 'Accuracy': acc, 'Precision': prec,
            'Recall': rec, 'F1': f1, 'ROC-AUC': auc
        })
        
        if auc > best_auc:
            best_auc = auc
            best_model = model
            best_model_name = name

    res_df = pd.DataFrame(results)
    print("\n--- Model Comparison ---")
    print(res_df.to_string(index=False))
    
    print(f"\nBest Model: {best_model_name} (AUC: {best_auc:.4f})")
    return best_model, res_df, X_test, y_test

def generate_visualizations(df, best_model, X_test):
    """
    Create plots for:
    - burn hotspots on map (latitude longitude)
    - feature importance
    - burn events by month
    - burn intensity heatmap
    """
    print("\nGenerating visualizations...")
    os.makedirs('burn_prediction/notebooks/plots', exist_ok=True)
    
    # 1. Burn hotspots on map
    plt.figure(figsize=(10, 8))
    high_risk = df[df['burn_risk'] == 1]
    plt.scatter(df['longitude'], df['latitude'], c='lightgray', alpha=0.1, label='Low Risk', s=1)
    plt.scatter(high_risk['longitude'], high_risk['latitude'], c='red', alpha=0.5, label='High Risk', s=5)
    plt.title('Burn Hotspots on Map')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.legend()
    plt.savefig('burn_prediction/notebooks/plots/hotspots_map.png')
    plt.close()
    
    # 2. Feature Importance
    if hasattr(best_model, 'feature_importances_'):
        plt.figure(figsize=(10, 6))
        importances = pd.Series(best_model.feature_importances_, index=X_test.columns)
        importances.nlargest(10).plot(kind='barh')
        plt.title('Top 10 Feature Importances')
        plt.savefig('burn_prediction/notebooks/plots/feature_importance.png')
        plt.close()
        
    # 3. Burn events by month
    plt.figure(figsize=(8, 5))
    monthly_burns = df[df['burn_risk'] == 1].groupby('month').size()
    monthly_burns.plot(kind='bar', color='coral')
    plt.title('High Risk Burn Events by Month')
    plt.xlabel('Month')
    plt.ylabel('Event Count')
    plt.savefig('burn_prediction/notebooks/plots/burns_by_month.png')
    plt.close()
    
    # 4. Burn intensity heatmap (Requires seaborn correlation for spatial intensity proxy)
    plt.figure(figsize=(10, 8))
    cols = ['brightness', 'frp', 'confidence', 'burn_risk', 'month']
    cols = [c for c in cols if c in df.columns]
    sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Burn Intensity & Feature Correlation Heatmap')
    plt.savefig('burn_prediction/notebooks/plots/intensity_heatmap.png')
    plt.close()
    print("Plots saved to 'burn_prediction/notebooks/plots/'.")

if __name__ == "__main__":
    from preprocess import load_and_preprocess_data
    from features import create_features, aggregate_historical_frequency
    
    # 1. Load data
    df = load_and_preprocess_data('../combined_burn_data.csv')
    
    # Subsample for hackathon performance (100k rows) while keeping class balance
    print(f"Original dataset size: {len(df)}")
    if len(df) > 100000:
        df = df.sample(n=100000, random_state=42)
        print(f"Subsampled down to 100k rows for rapid training.")
    
    # 2. Feature engineering
    df = create_features(df)
    df = aggregate_historical_frequency(df)
    
    # 3. Labels
    df = create_labels(df)
    
    # 4. Train
    feature_cols = [c for c in df.columns if c not in ['acq_date', 'acq_time', 'burn_risk', 'region_cluster', 'lat_bin', 'lon_bin']]
    X = df[feature_cols]
    y = df['burn_risk']
    
    best_model, results, X_test, y_test = train_and_evaluate(X, y)
    
    # 5. Save Model
    os.makedirs('burn_prediction/models', exist_ok=True)
    joblib.dump(best_model, 'burn_prediction/models/burn_prediction_model.pkl')
    print("Model saved to 'burn_prediction/models/burn_prediction_model.pkl'.")
    
    # 6. Optional: Features list for predict script
    joblib.dump(feature_cols, 'burn_prediction/models/model_features.pkl')
    
    # 7. Viz
    generate_visualizations(df, best_model, X_test)
