import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def run_cost_calculator(trips_df, diesel_price, driver_salary):
    """
    Computes per-trip cost breakdown: fuel, driver, tyre, maintenance, toll, loading, and total.
    """
    df = trips_df.copy()
    
    # 1. Fuel Cost = fuel_litres_filled * diesel_price
    # If fuel_litres_filled is missing, we can estimate it based on standard mileage (4.5 km/l)
    df['fuel_litres_filled'] = df['fuel_litres_filled'].fillna(df['km_driven'] / 4.5)
    df['fuel_cost'] = df['fuel_litres_filled'] * diesel_price
    
    # 2. Driver Cost = (driver_salary / 26) * trip_days_estimated
    # trip_days_estimated = km_driven / 400
    df['trip_days_estimated'] = df['km_driven'] / 400.0
    # Avoid zero days
    df['trip_days_estimated'] = df['trip_days_estimated'].apply(lambda x: max(0.5, x))
    df['driver_cost_per_trip'] = (driver_salary / 26.0) * df['trip_days_estimated']
    
    # 3. Tyre Cost = 3.20 * km_driven
    df['tyre_cost'] = 3.20 * df['km_driven']
    
    # 4. Maintenance Reserve = 1.80 * km_driven
    df['maintenance_reserve'] = 1.80 * df['km_driven']
    
    # 5. Toll Charges = toll_charges or estimate 2.10 * km_driven
    df['toll_charges_clean'] = df['toll_charges'].fillna(2.10 * df['km_driven'])
    
    # 6. Loading Charges = loading_charges or 0
    df['loading_charges_clean'] = df['loading_charges'].fillna(0.0)
    
    # 7. Total Trip Cost
    df['total_trip_cost'] = (
        df['fuel_cost'] + 
        df['driver_cost_per_trip'] + 
        df['tyre_cost'] + 
        df['maintenance_reserve'] + 
        df['toll_charges_clean'] + 
        df['loading_charges_clean']
    )
    
    # Cost per KM
    df['cost_per_km'] = df['total_trip_cost'] / df['km_driven']
    df.loc[df['km_driven'] == 0, 'cost_per_km'] = 0.0
    
    # Additional logic for revenue & profitability
    # If freight_rate_per_tonne is missing, assume average ₹1500 per tonne
    df['freight_rate_per_tonne'] = df['freight_rate_per_tonne'].fillna(1500.0)
    df['revenue'] = df['load_tonnes'] * df['freight_rate_per_tonne']
    df['profit'] = df['revenue'] - df['total_trip_cost']
    df['profit_margin_pct'] = (df['profit'] / df['revenue']) * 100.0
    df.loc[df['revenue'] == 0, 'profit_margin_pct'] = 0.0
    
    return df

def run_fuel_theft_detector(df, strict_mode=False):
    """
    Step 1 & 2: Expected fuel mileage based on load factor, IQR and Z-score anomaly detection.
    Step 3: Theft severity scoring and risk classification.
    """
    res_df = df.copy()
    
    # 1. Expected consumption
    # Capacity assumed to be 15.0 tonnes (standard 10-tyre truck)
    res_df['load_factor'] = res_df['load_tonnes'].fillna(10.0) / 15.0
    res_df['load_factor'] = res_df['load_factor'].clip(0.0, 1.2)
    
    conditions = [
        (res_df['load_factor'] < 0.4),
        (res_df['load_factor'] >= 0.4) & (res_df['load_factor'] <= 0.7),
        (res_df['load_factor'] > 0.7)
    ]
    choices = [5.2, 4.5, 3.8]  # TRUCK_MILEAGE_STANDARD
    
    res_df['truck_mileage_standard'] = np.select(conditions, choices, default=4.5)
    res_df['expected_litres'] = res_df['km_driven'] / res_df['truck_mileage_standard']
    res_df['fuel_variance'] = res_df['fuel_litres_filled'] - res_df['expected_litres']
    res_df['fuel_variance_pct'] = (res_df['fuel_variance'] / res_df['expected_litres']) * 100.0
    
    # Actual mileage achieved this trip
    res_df['fuel_efficiency'] = res_df['km_driven'] / res_df['fuel_litres_filled']
    res_df.loc[res_df['fuel_litres_filled'] == 0, 'fuel_efficiency'] = 0.0
    
    # 2. IQR & Z-Score anomaly per truck-route group
    # Clean grouping columns to prevent NaN keys and grouping failures
    res_df['truck_no'] = res_df['truck_no'].fillna("Unknown").astype(str)
    res_df['origin_city'] = res_df['origin_city'].fillna("Unknown").astype(str)
    res_df['destination_city'] = res_df['destination_city'].fillna("Unknown").astype(str)
    res_df['route_id'] = res_df['origin_city'] + " - " + res_df['destination_city']
    
    # IQR thresholds
    iqr_multiplier = 2.0 if strict_mode else 1.5
    z_threshold = -1.8 if strict_mode else -2.0
    
    anomalies = []
    z_scores_list = []
    
    # Group by truck and route
    groups = res_df.groupby(['truck_no', 'route_id'])
    
    # Global stats fallback
    global_mean = res_df['fuel_efficiency'].mean()
    global_std = res_df['fuel_efficiency'].std()
    
    for idx, row in res_df.iterrows():
        t_no = row['truck_no']
        r_id = row['route_id']
        eff = row['fuel_efficiency']
        
        # Get the group defensively
        if (t_no, r_id) in groups.groups:
            g_df = groups.get_group((t_no, r_id))
        else:
            g_df = pd.DataFrame()
        
        # Calculate IQR
        if len(g_df) >= 3:
            q1 = g_df['fuel_efficiency'].quantile(0.25)
            q3 = g_df['fuel_efficiency'].quantile(0.75)
            iqr = q3 - q1
            lower_fence = q1 - iqr_multiplier * iqr
            
            # Z-Score
            g_mean = g_df['fuel_efficiency'].mean()
            g_std = g_df['fuel_efficiency'].std()
            z = (eff - g_mean) / g_std if (g_std > 0 and not pd.isna(g_std)) else 0.0
        else:
            # Fallback to truck-level stats
            t_df = res_df[res_df['truck_no'] == t_no]
            if len(t_df) >= 3:
                q1 = t_df['fuel_efficiency'].quantile(0.25)
                q3 = t_df['fuel_efficiency'].quantile(0.75)
                iqr = q3 - q1
                lower_fence = q1 - iqr_multiplier * iqr
                
                t_mean = t_df['fuel_efficiency'].mean()
                t_std = t_df['fuel_efficiency'].std()
                z = (eff - t_mean) / t_std if (t_std > 0 and not pd.isna(t_std)) else 0.0
            else:
                # Fallback to global
                lower_fence = global_mean - 1.5 * (global_std if not pd.isna(global_std) else 0.5)
                z = (eff - global_mean) / global_std if (global_std > 0 and not pd.isna(global_std)) else 0.0
                
        # Flags
        iqr_flag = eff < lower_fence
        z_flag = z < z_threshold
        is_anomaly = iqr_flag or z_flag
        
        anomalies.append(is_anomaly)
        z_scores_list.append(z)
        
    res_df['is_anomaly'] = anomalies
    res_df['z_score'] = z_scores_list
    
    # 3. Theft Severity Scoring (0-100)
    # Prep helper stats: station counts and driver monthly flag counts
    # Driver total flagged count
    driver_flag_counts = {}
    
    # Let's count initial flags to use in scoring (first-pass)
    temp_flags = []
    for idx, row in res_df.iterrows():
        temp_flags.append(row['is_anomaly'])
    res_df['temp_flag'] = temp_flags
    
    # Count of flagged trips per driver in this month (assuming all data is from current month/dataset)
    driver_flag_counts = res_df[res_df['temp_flag'] == True].groupby('driver_name').size().to_dict()
    
    # Fuel station loyalty helper: station fills count per driver
    driver_station_counts = res_df.groupby(['driver_name', 'fuel_station']).size().reset_index(name='count')
    driver_total_fills = res_df.groupby('driver_name').size().to_dict()
    
    theft_scores = []
    theft_risks = []
    
    for idx, row in res_df.iterrows():
        d_name = row['driver_name']
        v_pct = row['fuel_variance_pct']
        z = row['z_score']
        sh = row['trip_start_hour']
        station = row['fuel_station']
        
        score = 0
        
        # +30 if fuel_variance_pct > 25%
        if v_pct > 25.0:
            score += 30
            
        # +25 if z_score < -2.5
        if z < -2.5:
            score += 25
            
        # +20 if same driver flagged on 3+ trips this month
        if driver_flag_counts.get(d_name, 0) >= 3:
            score += 20
            
        # +15 if anomaly at night (22 to 5)
        if not pd.isna(sh) and (sh >= 22 or sh <= 5):
            score += 15
            
        # +10 if fuel station is always the same (station loyalty anomaly)
        # We look at the percentage of driver's fills done at this station
        if not pd.isna(station):
            station_match = driver_station_counts[
                (driver_station_counts['driver_name'] == d_name) & 
                (driver_station_counts['fuel_station'] == station)
            ]
            if not station_match.empty:
                cnt = station_match.iloc[0]['count']
                total = driver_total_fills.get(d_name, 1)
                station_ratio = cnt / total
                if station_ratio >= 0.8:
                    score += 10
                    
        # Cap theft score at 100
        score = min(100, score)
        
        # Risk Badge
        if score >= 70:
            risk = "HIGH"
        elif score >= 40:
            risk = "MEDIUM"
        else:
            risk = "LOW"
            
        theft_scores.append(score)
        theft_risks.append(risk)
        
    res_df['theft_score'] = theft_scores
    res_df['theft_risk'] = theft_risks
    
    # Drop temp cols
    if 'temp_flag' in res_df.columns:
        res_df = res_df.drop(columns=['temp_flag'])
        
    return res_df

def run_driver_scorer(df):
    """
    Computes Driver Efficiency Score (0-100), Grades, and Fatigue Risk Index.
    """
    # Fleet statistics
    fleet_avg_eff = df['fuel_efficiency'].mean()
    fleet_median_cost_km = df['cost_per_km'].median()
    fleet_mean_cost_km = df['cost_per_km'].mean()
    
    driver_groups = df.groupby('driver_name')
    driver_scores = []
    
    for d_name, g in driver_groups:
        # 1. Fuel efficiency score: avg km/litre vs fleet avg -> 25 pts
        driver_avg_eff = g['fuel_efficiency'].mean()
        if fleet_avg_eff > 0:
            fuel_score = min(25.0, (driver_avg_eff / fleet_avg_eff) * 25.0)
        else:
            fuel_score = 15.0
            
        # 2. Cost per KM score: 25 pts if driver's avg cost_per_km < fleet median, penalty if above
        driver_avg_cost_km = g['cost_per_km'].mean()
        if driver_avg_cost_km < fleet_median_cost_km:
            cost_score = 25.0
        else:
            # Proportional penalty: reduced from 25
            excess_ratio = (driver_avg_cost_km - fleet_median_cost_km) / (fleet_median_cost_km if fleet_median_cost_km > 0 else 1.0)
            cost_score = max(0.0, 25.0 * (1.0 - excess_ratio))
            
        # 3. On-Time score: 15 pts.
        # Since we don't have actual trip duration, let's look at average daily speed or estimate speed.
        # Let's say drivers average trip days. In standard data, trip_days_estimated = km / 400.
        # Let's check if the driver completed it in time. We simulate actual days vs estimated.
        # For calculation: on_time = km_driven / (trip_days * 400) * 15.
        # We can simulate 'trip_days_actual' by taking estimated days and adding some variance.
        # Let's assume trip_days_actual = trip_days_estimated * random_factor (from sample data).
        # If not present, we fallback to 14.5 points out of 15.
        # In our sample data, let's create actual_days = trip_days_estimated + some delay.
        # Let's compute average on_time_ratio.
        if 'actual_days' in g.columns:
            # sum(km) / (sum(actual_days) * 400)
            tot_km = g['km_driven'].sum()
            tot_days = g['actual_days'].sum()
            on_time_ratio = tot_km / (tot_days * 400.0) if tot_days > 0 else 1.0
            on_time_score = min(15.0, on_time_ratio * 15.0)
        else:
            # Fallback based on average km run
            on_time_score = 14.0
            
        # 4. Load Utilisation score: 15 pts
        avg_lf = g['load_factor'].mean() if 'load_factor' in g.columns else 0.6
        load_score = min(15.0, avg_lf * 15.0)
        
        # 5. Theft penalty: -20 pts if HIGH theft, -10 pts for MEDIUM
        high_thefts = g[g['theft_risk'] == "HIGH"]
        med_thefts = g[g['theft_risk'] == "MEDIUM"]
        penalty = 0
        if len(high_thefts) > 0:
            penalty -= 20
        elif len(med_thefts) > 0:
            penalty -= 10
            
        # 6. Consistency score: 20 pts
        # Inverse of standard deviation of cost_per_km
        driver_std_cost = g['cost_per_km'].std()
        if len(g) <= 1 or pd.isna(driver_std_cost) or driver_std_cost == 0:
            consistency_score = 20.0
        else:
            # Normalized based on fleet mean
            var_coef = driver_std_cost / fleet_mean_cost_km
            consistency_score = max(0.0, 20.0 * (1.0 - var_coef))
            
        # Total score
        total_score = round(fuel_score + cost_score + on_time_score + load_score + penalty + consistency_score, 1)
        total_score = max(0.0, min(100.0, total_score))
        
        # Grade: A = 80+, B = 65–79, C = 50–64, D = below 50
        if total_score >= 80.0:
            grade = "A"
        elif total_score >= 65.0:
            grade = "B"
        elif total_score >= 50.0:
            grade = "C"
        else:
            grade = "D"
            
        # Best route (most profitable route for this driver)
        route_profits = g.groupby('route_id')['profit'].mean()
        best_route = route_profits.idxmax() if not route_profits.empty else "N/A"
        
        # Theft flag count
        theft_flag_count = len(g[g['theft_risk'].isin(["HIGH", "MEDIUM"])])
        
        # 7. FATIGUE RISK INDEX:
        # Start at 0
        fatigue_score = 0
        
        # a) +30 if any trip has km_driven > 700 in single day
        if (g['km_driven'] > 700).any():
            fatigue_score += 30
            
        # b) +25 if driver has 5+ consecutive working days without a gap
        # We sort dates and check for consecutive sequence
        dates = sorted(g['trip_date'].dropna().unique())
        consecutive_run = 1
        max_consecutive = 1
        for i in range(len(dates) - 1):
            delta = (dates[i+1] - dates[i]).days
            if delta <= 1:
                consecutive_run += 1
                max_consecutive = max(max_consecutive, consecutive_run)
            else:
                consecutive_run = 1
        if max_consecutive >= 5:
            fatigue_score += 25
            
        # c) +25 if 3+ trips in past 7 days each > 500km
        # We check moving window of 7 days
        trips_over_500 = g[g['km_driven'] > 500].sort_values('trip_date')
        high_vol_days = False
        if len(trips_over_500) >= 3:
            dates_500 = trips_over_500['trip_date'].tolist()
            for i in range(len(dates_500) - 2):
                if (dates_500[i+2] - dates_500[i]).days <= 7:
                    high_vol_days = True
                    break
        if high_vol_days:
            fatigue_score += 25
            
        # d) +20 if trip start before 5am
        if (g['trip_start_hour'] < 5).any():
            fatigue_score += 20
            
        if fatigue_score >= 50:
            fatigue_risk = "HIGH"
        elif fatigue_score >= 25:
            fatigue_risk = "MEDIUM"
        else:
            fatigue_risk = "LOW"
            
        driver_scores.append({
            "driver_name": d_name,
            "fuel_score": round(fuel_score, 1),
            "cost_score": round(cost_score, 1),
            "on_time_score": round(on_time_score, 1),
            "load_score": round(load_score, 1),
            "consistency_score": round(consistency_score, 1),
            "score": total_score,
            "grade": grade,
            "best_route": best_route,
            "avg_cost_km": round(driver_avg_cost_km, 2),
            "theft_flag_count": theft_flag_count,
            "fatigue_score": fatigue_score,
            "fatigue_risk": fatigue_risk,
            "max_consecutive_days": max_consecutive
        })
        
    return pd.DataFrame(driver_scores)
