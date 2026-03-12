from src.predict import predict_burn_risk
import json

def run_app():
    print("=== Crop Residue Burn Prediction API ===")
    
    # 1. Simulate an incoming API request with new satellite parameters
    print("\nReceiving new satellite data point for Region: Punjab (Lat: ~30.5, Lon: ~75.0)...")
    
    api_request_payload = {
        'latitude': 30.5,
        'longitude': 75.0,
        'brightness': 335.5,
        'frp': 55.4,
        'confidence': 92,
        'month': 11,
        'day_of_year': 305,
        'hour_of_day': 14,
        'season': 4,
        'is_harvest_season': 1,
        'is_extreme_bright': 1,
        'is_high_frp': 1,
        'historical_7d_burn_freq': 12
    }
    
    print("Input Features:", json.dumps(api_request_payload, indent=2))
    
    # 2. Call our API ready function
    print("\nProcessing prediction...")
    result = predict_burn_risk(api_request_payload)
    
    # 3. Output result
    print("\n--- Final Output ---")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    run_app()
