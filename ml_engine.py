import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Try imports with fallbacks
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def generate_synthetic_history():
    """Generates 200 synthetic maintenance records for training."""
    np.random.seed(101)
    n_samples = 200
    
    cumulative_km = np.random.uniform(10000, 150000, n_samples)
    load_factor_avg = np.random.uniform(0.3, 0.95, n_samples)
    fuel_efficiency_avg = np.random.uniform(3.0, 5.5, n_samples)
    trip_count = np.random.randint(5, 60, n_samples)
    long_haul_ratio = np.random.uniform(0.1, 0.8, n_samples)
    driver_count = np.random.randint(1, 5, n_samples)
    
    # Target formula:
    # base_maintenance = 8500 + (cumulative_km * 0.42) + (load_factor_avg * 12000) - (fuel_efficiency_avg * 800)
    noise = np.random.normal(0, 1200, n_samples)
    maintenance_cost = (
        8500 + 
        (cumulative_km * 0.42) + 
        (load_factor_avg * 12000.0) - 
        (fuel_efficiency_avg * 800.0) + 
        noise
    )
    # Ensure no negative costs
    maintenance_cost = np.clip(maintenance_cost, 2000, None)
    
    df = pd.DataFrame({
        "cumulative_km": cumulative_km,
        "load_factor_avg": load_factor_avg,
        "fuel_efficiency_avg": fuel_efficiency_avg,
        "trip_count": trip_count,
        "long_haul_ratio": long_haul_ratio,
        "driver_count": driver_count,
        "maintenance_cost": maintenance_cost
    })
    
    return df

def train_lgbm_model(active_trucks_features):
    """
    Trains LightGBM (or fallback RandomForest) on 200 historical records,
    evaluates using 5-fold CV, and predicts maintenance cost for active fleet.
    """
    train_df = generate_synthetic_history()
    features = ["cumulative_km", "load_factor_avg", "fuel_efficiency_avg", "trip_count", "long_haul_ratio", "driver_count"]
    
    X = train_df[features]
    y = train_df["maintenance_cost"]
    
    # 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_scores = []
    mae_scores = []
    
    for train_idx, val_idx in kf.split(X):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        if LGB_AVAILABLE:
            model = lgb.LGBMRegressor(n_estimators=50, max_depth=5, learning_rate=0.1, random_state=42, verbose=-1)
            model.fit(X_train, y_train)
        else:
            model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
            model.fit(X_train, y_train)
            
        preds = model.predict(X_val)
        r2_scores.append(r2_score(y_val, preds))
        mae_scores.append(mean_absolute_error(y_val, preds))
        
    avg_r2 = np.mean(r2_scores)
    avg_mae = np.mean(mae_scores)
    
    # Train final model on all data
    if LGB_AVAILABLE:
        final_model = lgb.LGBMRegressor(n_estimators=50, max_depth=5, learning_rate=0.1, random_state=42, verbose=-1)
        final_model.fit(X, y)
    else:
        final_model = RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)
        final_model.fit(X, y)
        
    # Predict for active trucks
    predictions = []
    shap_explanations = []
    
    if not active_trucks_features.empty:
        X_active = active_trucks_features[features]
        predictions = final_model.predict(X_active)
        
        # Calculate SHAP or fallback attribution
        if SHAP_AVAILABLE and LGB_AVAILABLE:
            try:
                explainer = shap.TreeExplainer(final_model)
                shap_values = explainer.shap_values(X_active)
                # Save SHAP values formatted for graphing
                for i in range(len(X_active)):
                    shap_explanations.append({
                        features[j]: shap_values[i][j] for j in range(len(features))
                    })
            except Exception:
                # Fallback to linear feature attribution
                shap_explanations = compute_fallback_shap(X_active, X.mean())
        else:
            # Fallback to linear feature attribution
            shap_explanations = compute_fallback_shap(X_active, X.mean())
    
    return {
        "r2": avg_r2,
        "mae": avg_mae,
        "predictions": predictions,
        "shap_values": shap_explanations,
        "model": final_model
    }

def compute_fallback_shap(X_active, X_mean):
    """
    Computes a mathematical fallback for SHAP values using normalized feature deviations
    multiplied by approximate target coefficients from the base formula.
    """
    features = ["cumulative_km", "load_factor_avg", "fuel_efficiency_avg", "trip_count", "long_haul_ratio", "driver_count"]
    # Coefficients based on target formula:
    # cost = 0.42 * cumulative_km + 12000 * load_factor - 800 * fuel_eff
    coeffs = {
        "cumulative_km": 0.42,
        "load_factor_avg": 12000.0,
        "fuel_efficiency_avg": -800.0,
        "trip_count": 150.0,       # simulated small correlation
        "long_haul_ratio": 800.0,  # simulated correlation
        "driver_count": 200.0       # simulated correlation
    }
    
    attributions = []
    for idx, row in X_active.iterrows():
        attr = {}
        for f in features:
            diff = row[f] - X_mean[f]
            attr[f] = diff * coeffs[f]
        attributions.append(attr)
    return attributions

def run_prophet_forecasting(trips_df, active_trucks_features):
    """
    Forecasts weekly cumulative km to predict next service dates using Prophet.
    Falls back to LinearRegression if Prophet fails or is not available.
    """
    forecasts = {}
    today = datetime(2026, 5, 23)
    
    # 1. Prep weekly cumulative km per truck from historical trips
    df = trips_df.copy()
    df['trip_date'] = pd.to_datetime(df['trip_date'])
    
    # Weekly group
    df['week_start'] = df['trip_date'].dt.to_period('W').dt.start_time
    
    for idx, row in active_trucks_features.iterrows():
        t_no = row['truck_no']
        curr_cum = row['cumulative_km']
        
        # Get truck trips
        t_trips = df[df['truck_no'] == t_no].sort_values('trip_date')
        
        # If no trips, assume default weekly mileage
        if t_trips.empty:
            avg_weekly_km = 1200.0
            weekly_history = pd.DataFrame({
                'ds': [today - timedelta(weeks=w) for w in reversed(range(8))],
                'y': [curr_cum - w * avg_weekly_km for w in reversed(range(8))]
            })
        else:
            # Group by week and sum km
            weekly_kms = t_trips.groupby('week_start')['km_driven'].sum().reset_index()
            weekly_kms = weekly_kms.rename(columns={'week_start': 'ds', 'km_driven': 'y'})
            
            # Pad with recent weeks if needed
            if len(weekly_kms) < 4:
                # generate weekly intervals
                ds_list = [today - timedelta(weeks=w) for w in reversed(range(8))]
                y_list = [curr_cum - w * 1200.0 for w in reversed(range(8))]
                weekly_history = pd.DataFrame({'ds': ds_list, 'y': y_list})
            else:
                # Cumulative sum working backwards from current
                weekly_kms = weekly_kms.sort_values('ds')
                # Cumulate from oldest to newest
                weekly_kms['cum_y'] = weekly_kms['y'].cumsum()
                # Offset so the last point matches current cumulative km
                offset = curr_cum - weekly_kms['cum_y'].iloc[-1]
                weekly_kms['y'] = weekly_kms['cum_y'] + offset
                weekly_history = weekly_kms[['ds', 'y']]
        
        # Run Prophet or Linear fallback
        next_service_milestone = ((curr_cum // 10000) + 1) * 10000
        # If very close, check next next
        if next_service_milestone - curr_cum < 100:
            next_service_milestone += 10000
            
        km_needed = next_service_milestone - curr_cum
        
        forecast_dates = []
        forecast_vals = []
        
        if PROPHET_AVAILABLE and len(weekly_history) >= 8:
            try:
                # Silence prophet logs
                import logging
                logging.getLogger('prophet').setLevel(logging.WARNING)
                
                m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
                m.fit(weekly_history)
                
                # Project 12 weeks
                future = m.make_future_dataframe(periods=12, freq='W')
                forecast = m.predict(future)
                
                # Get the future projections (only rows after historical dates)
                future_forecast = forecast[forecast['ds'] > weekly_history['ds'].max()]
                forecast_dates = future_forecast['ds'].tolist()
                forecast_vals = future_forecast['yhat'].tolist()
            except Exception:
                forecast_dates, forecast_vals = run_linear_regression_forecast(weekly_history)
        else:
            forecast_dates, forecast_vals = run_linear_regression_forecast(weekly_history)
            
        # Predict when we cross the milestone
        service_date = today + timedelta(days=90) # default fallback
        days_rem = 90
        
        # Search the forecast
        found = False
        for dt, val in zip(forecast_dates, forecast_vals):
            if val >= next_service_milestone:
                service_date = dt
                days_rem = (dt - today).days
                found = True
                break
                
        if not found:
            # Extrapolate using last week's avg velocity
            # estimate avg weekly km
            avg_weekly_km = max(300.0, (weekly_history['y'].iloc[-1] - weekly_history['y'].iloc[0]) / len(weekly_history))
            weeks_needed = km_needed / avg_weekly_km
            days_rem = int(weeks_needed * 7)
            service_date = today + timedelta(days=days_rem)
            
        # Ensure days_rem is non-negative
        days_rem = max(1, days_rem)
        
        forecasts[t_no] = {
            "cumulative_km": curr_cum,
            "next_service": next_service_milestone,
            "km_to_service": km_needed,
            "days_to_service": days_rem,
            "predicted_date": service_date.strftime("%Y-%m-%d"),
            "weekly_forecast_dates": [d.strftime("%Y-%m-%d") for d in forecast_dates],
            "weekly_forecast_vals": [round(v, 1) for v in forecast_vals]
        }
        
    return forecasts

def run_linear_regression_forecast(weekly_history):
    """Fallback linear regression for weekly cumulative km forecasting."""
    X_time = np.array((weekly_history['ds'] - weekly_history['ds'].min()).dt.days).reshape(-1, 1)
    y_val = weekly_history['y'].values
    
    lr = LinearRegression()
    lr.fit(X_time, y_val)
    
    last_ds = weekly_history['ds'].max()
    forecast_dates = [last_ds + timedelta(weeks=w) for w in range(1, 13)]
    forecast_times = np.array([(d - weekly_history['ds'].min()).days for d in forecast_dates]).reshape(-1, 1)
    
    forecast_vals = lr.predict(forecast_times)
    
    return forecast_dates, forecast_vals
