import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================
# PART 1: BURN PREDICTION MODEL
# ============================================

class BurnPredictor:
    """
    Predicts probability of burning events 1-2 weeks in advance
    """
    
    def __init__(self):
        self.model = None
        self.feature_importance = None
        self.scaler = StandardScaler()
    
    def prepare_features(self, df):
        """
        Engineer features from raw satellite data
        """
        print("🔄 Engineering features...")
        
        # Convert date
        df['acq_date'] = pd.to_datetime(df['acq_date'])
        df['day_of_year'] = df['acq_date'].dt.dayofyear
        df['month'] = df['acq_date'].dt.month
        df['week'] = df['acq_date'].dt.isocalendar().week
        df['year'] = df['acq_date'].dt.year
        
        # Create grid cells (approx 10km x 10km)
        df['lat_bin'] = (df['latitude'] * 10).round() / 10
        df['lon_bin'] = (df['longitude'] * 10).round() / 10
        df['grid_cell'] = df['lat_bin'].astype(str) + '_' + df['lon_bin'].astype(str)
        
        # Intensity features
        df['high_intensity'] = (df['frp'] > df['frp'].median()).astype(int)
        df['very_high_intensity'] = (df['frp'] > df['frp'].quantile(0.75)).astype(int)
        
        # Confidence features
        df['high_confidence'] = (df['confidence'] > 80).astype(int)
        
        # Night burning (potential illegal activity)
        df['night_burning'] = (df['daynight'] == 'night').astype(int)
        
        # Temporal features
        df['is_weekend'] = df['acq_date'].dt.dayofweek.isin([5, 6]).astype(int)
        df['harvest_season'] = df['month'].isin([10, 11, 4, 5]).astype(int)  # Oct-Nov, Apr-May
        
        return df
    
    def create_aggregated_dataset(self, df):
        """
        Create daily aggregated features per grid cell
        """
        print("🔄 Creating daily aggregated dataset...")
        
        # Daily aggregation per grid cell
        daily = df.groupby(['grid_cell', 'acq_date']).agg({
            'frp': ['sum', 'mean', 'max', 'count'],
            'confidence': 'mean',
            'night_burning': 'sum',
            'high_intensity': 'sum',
            'very_high_intensity': 'sum',
            'latitude': 'first',
            'longitude': 'first',
            'month': 'first',
            'harvest_season': 'first'
        }).reset_index()
        
        # Flatten column names
        daily.columns = ['grid_cell', 'date', 'total_frp', 'avg_frp', 'max_frp', 
                        'burn_count', 'avg_confidence', 'night_burns', 
                        'high_intensity_count', 'very_high_intensity_count',
                        'latitude', 'longitude', 'month', 'harvest_season']
        
        return daily
    
    def create_lag_features(self, daily_df, lags=[1, 3, 7, 14]):
        """
        Create lag features for prediction
        """
        print(f"🔄 Creating lag features for {lags}...")
        
        # Sort by date
        daily_df = daily_df.sort_values(['grid_cell', 'date'])
        
        for lag in lags:
            # Burn count lags
            daily_df[f'burn_count_lag_{lag}d'] = daily_df.groupby('grid_cell')['burn_count'].shift(lag)
            
            # FRP lags
            daily_df[f'total_frp_lag_{lag}d'] = daily_df.groupby('grid_cell')['total_frp'].shift(lag)
            daily_df[f'avg_frp_lag_{lag}d'] = daily_df.groupby('grid_cell')['avg_frp'].shift(lag)
            
            # Night burning pattern
            daily_df[f'night_burns_lag_{lag}d'] = daily_df.groupby('grid_cell')['night_burns'].shift(lag)
        
        # Rolling statistics
        for window in [7, 14]:
            daily_df[f'burn_count_roll_mean_{window}d'] = daily_df.groupby('grid_cell')['burn_count'].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            daily_df[f'burn_count_roll_std_{window}d'] = daily_df.groupby('grid_cell')['burn_count'].transform(
                lambda x: x.rolling(window, min_periods=1).std()
            )
            daily_df[f'total_frp_roll_mean_{window}d'] = daily_df.groupby('grid_cell')['total_frp'].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
        
        # Create target variables (predict next 7 days)
        daily_df['target_burn_next_week'] = (
            daily_df.groupby('grid_cell')['burn_count']
            .shift(-7)
            .fillna(0) > 0
        ).astype(int)
        
        daily_df['target_intensity_next_week'] = (
            daily_df.groupby('grid_cell')['total_frp']
            .shift(-7)
            .fillna(0)
        )
        
        return daily_df
    
    def train(self, df):
        """
        Train the burn prediction model
        """
        print("\n" + "="*60)
        print("TRAINING BURN PREDICTION MODEL")
        print("="*60)
        
        # Prepare features
        df = self.prepare_features(df)
        daily_df = self.create_aggregated_dataset(df)
        daily_df = self.create_lag_features(daily_df)
        
        # Remove rows with NaN (from lag features)
        model_df = daily_df.dropna()
        
        # Define features
        feature_cols = [col for col in model_df.columns if any(x in col for x in [
            'lag', 'roll', 'month', 'harvest_season', 'avg_confidence'
        ])]
        
        print(f"📊 Using {len(feature_cols)} features")
        
        X = model_df[feature_cols]
        y_binary = model_df['target_burn_next_week']
        y_intensity = model_df['target_intensity_next_week']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train binary classification model
        print("\n🔄 Training XGBoost classifier...")
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            early_stopping_rounds=10
        )
        
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_test_scaled, y_test)],
            verbose=False
        )
        
        # Predictions
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Evaluation
        print("\n📊 Model Performance:")
        print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
        print(f"  Precision: {precision_score(y_test, y_pred):.3f}")
        print(f"  Recall:    {recall_score(y_test, y_pred):.3f}")
        print(f"  F1-Score:  {f1_score(y_test, y_pred):.3f}")
        print(f"  ROC-AUC:   {roc_auc_score(y_test, y_pred_proba):.3f}")
        
        # Feature importance
        self.feature_importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔝 Top 10 Important Features:")
        print(self.feature_importance.head(10))
        
        return model_df
    
    def predict_risk(self, latest_aggregated_data, days_ahead=7):
        """
        Predict burn risk for new aggregated data
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        feature_cols = [col for col in latest_aggregated_data.columns if any(x in col for x in [
            'lag', 'roll', 'month', 'harvest_season', 'avg_confidence'
        ])]
        
        X_pred = latest_aggregated_data[feature_cols]
        X_pred_scaled = self.scaler.transform(X_pred)
        
        # Predict
        probabilities = self.model.predict_proba(X_pred_scaled)[:, 1]
        
        # Create risk zones
        results = latest_aggregated_data[['grid_cell', 'latitude', 'longitude', 'date']].copy()
        results.rename(columns={'date': 'acq_date'}, inplace=True)
        results['burn_probability'] = probabilities
        results['risk_level'] = pd.cut(
            probabilities,
            bins=[0, 0.3, 0.7, 1.0],
            labels=['Low', 'Medium', 'High'],
            include_lowest=True
        )
        
        return results


# ============================================
# PART 2: ECONOMIC VIABILITY MODEL
# ============================================

class EconomicViabilityModel:
    """
    Calculates economic value of crop residue alternatives
    """
    
    def __init__(self):
        # Market prices (INR per ton) - can be updated with real data
        self.market_prices = {
            'bioenergy': 1500,      # Biomass power plants
            'compost': 800,          # Organic fertilizer
            'biochar': 2500,         # High-value soil amendment
            'pellets': 2000,         # Fuel pellets
            'animal_feed': 1200,     # Processed feed
            'paper_pulp': 1800       # Paper industry
        }
        
        # Cost factors
        self.collection_cost_per_ton = 200    # INR per ton
        self.transport_cost_per_km_per_ton = 5  # INR per km per ton
        self.processing_cost = {
            'bioenergy': 300,
            'compost': 150,
            'biochar': 500,
            'pellets': 400,
            'animal_feed': 250,
            'paper_pulp': 350
        }
    
    def estimate_residue_from_fires(self, df):
        """
        Estimate biomass from fire radiative power
        Based on: 1 MW FRP ≈ 0.5 tons biomass burning (simplified)
        """
        df['estimated_biomass_tons'] = df['frp'] * 0.5
        return df
    
    def calculate_alternative_value(self, df):
        """
        Calculate value of residue for different uses
        """
        print("\n" + "="*60)
        print("ECONOMIC VIABILITY ANALYSIS")
        print("="*60)
        
        # Estimate total biomass from fires
        total_biomass = df['estimated_biomass_tons'].sum()
        print(f"\n🔥 Total biomass burned: {total_biomass:,.0f} tons")
        
        # Calculate value for each alternative
        results = []
        for use, price in self.market_prices.items():
            gross_value = total_biomass * price
            total_cost = total_biomass * (
                self.collection_cost_per_ton + 
                self.processing_cost[use]
            )
            net_value = gross_value - total_cost
            
            results.append({
                'use_case': use,
                'price_per_ton': price,
                'gross_value_crore': gross_value / 10_000_000,  # In crores
                'total_cost_crore': total_cost / 10_000_000,
                'net_value_crore': net_value / 10_000_000,
                'profit_margin': (net_value / gross_value * 100) if gross_value > 0 else 0
            })
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('net_value_crore', ascending=False)
        
        print("\n💰 Economic Value by Use Case (in Crores INR):")
        print(results_df.to_string(index=False))
        
        return results_df
    
    def optimize_collection_hubs(self, burn_locations, num_hubs=5):
        """
        Simple optimization for collection hub locations
        """
        from sklearn.cluster import KMeans
        
        print(f"\n📍 Optimizing {num_hubs} collection hubs...")
        
        # Cluster burn locations to find optimal hub positions
        coords = burn_locations[['latitude', 'longitude']].values
        kmeans = KMeans(n_clusters=num_hubs, random_state=42)
        burn_locations['hub_cluster'] = kmeans.fit_predict(coords)
        
        # Hub locations
        hubs = []
        for i in range(num_hubs):
            cluster_points = burn_locations[burn_locations['hub_cluster'] == i]
            hub_location = {
                'hub_id': i,
                'latitude': cluster_points['latitude'].mean(),
                'longitude': cluster_points['longitude'].mean(),
                'serves_burns': len(cluster_points),
                'total_biomass': cluster_points['estimated_biomass_tons'].sum()
            }
            hubs.append(hub_location)
        
        hubs_df = pd.DataFrame(hubs)
        
        print("\n🏭 Recommended Collection Hubs:")
        print(hubs_df.to_string(index=False))
        
        return hubs_df, burn_locations
    
    def calculate_farmer_incentive(self, df, use_case='bioenergy'):
        """
        Calculate per-farmer incentives
        """
        # Assume average farm size and residue generation
        avg_residue_per_acre = 2.5  # tons
        price_per_ton = self.market_prices[use_case]
        collection_cost = self.collection_cost_per_ton + self.processing_cost[use_case]
        
        # Net farmer income per acre
        income_per_acre = (price_per_ton - collection_cost) * avg_residue_per_acre
        
        print(f"\n👨‍🌾 Farmer Economics ({use_case}):")
        print(f"  Income per acre: ₹{income_per_acre:,.0f}")
        print(f"  Income for 5-acre farm: ₹{income_per_acre * 5:,.0f}")
        print(f"  Income for 10-acre farm: ₹{income_per_acre * 10:,.0f}")
        
        return income_per_acre
    
    def identify_buyers(self, region):
        """
        Identify potential buyers (simplified - would connect to real database)
        """
        buyers = {
            'Punjab': [
                {'name': 'Punjab Biomass Power', 'location': 'Ludhiana', 'demand_tons': 50000, 'price': 1600},
                {'name': 'Green Fertilizers Ltd', 'location': 'Jalandhar', 'demand_tons': 30000, 'price': 900},
                {'name': 'EcoBiochar Industries', 'location': 'Amritsar', 'demand_tons': 10000, 'price': 2600}
            ],
            'Haryana': [
                {'name': 'Haryana Renewables', 'location': 'Karnal', 'demand_tons': 40000, 'price': 1550},
                {'name': 'Agri Compost Co', 'location': 'Hisar', 'demand_tons': 25000, 'price': 850}
            ]
        }
        
        return buyers.get(region, [])


# ============================================
# PART 3: INTEGRATED SOLUTION
# ============================================

class IntegratedSolution:
    """
    Combines burn prediction and economic viability
    """
    
    def __init__(self):
        self.burn_predictor = BurnPredictor()
        self.economic_model = EconomicViabilityModel()
    
    def run_complete_analysis(self, df):
        """
        Run complete pipeline
        """
        print("\n" + "="*70)
        print("COMPLETE BURN PREDICTION & ECONOMIC VIABILITY ANALYSIS")
        print("="*70)
        
        # Part 1: Burn Prediction
        print("\n📊 PHASE 1: BURN PREDICTION")
        print("-" * 40)
        
        # Prepare data
        df = self.burn_predictor.prepare_features(df)
        df = self.economic_model.estimate_residue_from_fires(df)
        
        # Train model
        model_df = self.burn_predictor.train(df)
        
        # Get high-risk zones
        latest_data = model_df.sort_values('date').groupby('grid_cell').last().reset_index()
        risk_zones = self.burn_predictor.predict_risk(latest_data)
        
        high_risk = risk_zones[risk_zones['risk_level'] == 'High']
        print(f"\n⚠️ High Risk Zones Identified: {len(high_risk)} grid cells")
        
        # Part 2: Economic Viability
        print("\n💰 PHASE 2: ECONOMIC VIABILITY")
        print("-" * 40)
        
        # Calculate alternative values
        economic_results = self.economic_model.calculate_alternative_value(df)
        
        # Optimize collection hubs
        hubs, df_with_hubs = self.economic_model.optimize_collection_hubs(
            df[df['estimated_biomass_tons'] > 0],
            num_hubs=5
        )
        
        # Calculate farmer incentives
        income_per_acre = self.economic_model.calculate_farmer_incentive(df)
        
        # Part 3: Integrated Recommendations
        print("\n🎯 PHASE 3: INTEGRATED RECOMMENDATIONS")
        print("-" * 40)
        
        best_use = economic_results.iloc[0]['use_case']
        best_value = economic_results.iloc[0]['net_value_crore']
        
        print(f"\n✅ Best Alternative Use: {best_use}")
        print(f"✅ Potential Value: ₹{best_value:.2f} Crores")
        print(f"✅ High-Risk Zones: {len(high_risk)} areas need intervention")
        print(f"✅ Collection Hubs: {len(hubs)} hubs recommended")
        
        # Create summary
        summary = {
            'total_burns': len(df),
            'total_biomass_tons': df['estimated_biomass_tons'].sum(),
            'high_risk_zones': len(high_risk),
            'best_alternative': best_use,
            'potential_value_crores': best_value,
            'farmer_income_per_acre': income_per_acre
        }
        
        return summary, risk_zones, economic_results, hubs
    
    def generate_report(self, summary, risk_zones, economic_results, hubs):
        """
        Generate human-readable report
        """
        report = f"""
╔══════════════════════════════════════════════════════════════╗
║           BURN PREDICTION & ECONOMIC VIABILITY REPORT        ║
╚══════════════════════════════════════════════════════════════╝

📊 KEY METRICS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Total Burns Analyzed: {summary['total_burns']:,}
• Total Biomass: {summary['total_biomass_tons']:,.0f} tons
• High-Risk Zones: {summary['high_risk_zones']} areas
• Best Alternative: {summary['best_alternative']}
• Potential Value: ₹{summary['potential_value_crores']:.2f} Crores
• Farmer Income: ₹{summary['farmer_income_per_acre']:,.0f} per acre

⚠️ TOP HIGH-RISK ZONES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        for _, row in risk_zones.head().iterrows():
            report += f"  • ({row['latitude']:.2f}, {row['longitude']:.2f}) - {row['burn_probability']:.1%} risk\n"
        
        report += """
💰 TOP ALTERNATIVE USES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        for _, row in economic_results.head().iterrows():
            report += f"  • {row['use_case']}: ₹{row['net_value_crore']:.2f} Crores\n"
        
        report += """
🏭 RECOMMENDED COLLECTION HUBS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        for _, row in hubs.iterrows():
            report += f"  • Hub {row['hub_id']}: ({row['latitude']:.2f}, {row['longitude']:.2f}) - {row['total_biomass']:,.0f} tons\n"
        
        print(report)
        return report


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    
    # Load your combined data
    print("📂 Loading combined data...")
    df = pd.read_csv('combined_burn_data.csv')
    print(f"✅ Loaded {len(df):,} rows")
    
    # Run integrated analysis
    solution = IntegratedSolution()
    summary, risk_zones, economic_results, hubs = solution.run_complete_analysis(df)
    
    # Generate report
    report = solution.generate_report(summary, risk_zones, economic_results, hubs)
    
    # Save results
    print("\n💾 Saving results...")
    risk_zones.to_csv('burn_risk_zones.csv', index=False)
    economic_results.to_csv('economic_viability.csv', index=False)
    hubs.to_csv('collection_hubs.csv', index=False)
    
    print("\n✅ Analysis complete! Results saved to CSV files.")