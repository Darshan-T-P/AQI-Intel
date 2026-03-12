import joblib
import pandas as pd
import numpy as np

def predict_burn_risk(input_features: dict):
    """
    Predict probability of burn risk.
    
    Args:
    input_features (dict): A dictionary of preprocessed feature names and their values 
                           appropriate for the trained model.
                           e.g., {'latitude': 30.2, 'month': 4, 'brightness': 315.0, ...}
                           
    Returns:
    dict: {
        "burn_probability": float (0-1),
        "risk_level": "low" | "medium" | "high"
    }
    """
    try:
        # Load the saved model and feature list 
        model = joblib.load('burn_prediction/models/burn_prediction_model.pkl')
        feature_cols = joblib.load('burn_prediction/models/model_features.pkl')
        
        # Ensure all required features are present, fill with 0/median if missing in a real pipeline
        df = pd.DataFrame([input_features])
        
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0 # Default fallback
                
        # Reorder to match training
        X = df[feature_cols]
        
        prob = model.predict_proba(X)[0][1]
        
        if prob > 0.7:
            risk = "high"
        elif prob > 0.3:
            risk = "medium"
        else:
            risk = "low"
            
        return {
            "burn_probability": round(prob, 4),
            "risk_level": risk
        }
        
    except FileNotFoundError:
        return {"error": "Model not found. Run train_model.py first to generate the .pkl file."}
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    # Example test
    sample_input = {
        'latitude': 30.5, 'longitude': 75.0, 'brightness': 325.0,
        'frp': 45.2, 'confidence': 85, 'month': 10, 'day_of_year': 290,
        'hour_of_day': 13, 'season': 4, 'is_harvest_season': 1,
        'is_extreme_bright': 1, 'is_high_frp': 0, 'historical_7d_burn_freq': 5
    }
    print("Test Prediction:")
    print(predict_burn_risk(sample_input))
