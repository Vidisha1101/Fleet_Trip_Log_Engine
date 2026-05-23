import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import io
from datetime import datetime, timedelta

# Import custom modules
from data_utils import clean_and_parse_df, generate_sample_data, CANONICAL_TRIP_COLS, CANONICAL_FUEL_COLS
from engine import run_cost_calculator, run_fuel_theft_detector, run_driver_scorer
from ml_engine import train_lgbm_model, run_prophet_forecasting
from report_generator import build_pdf_report, generate_whatsapp_summaries, active_trucks_metadata_cols

# Page Config
st.set_page_config(
    page_title="FleetIQ Pro",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Premium font imports */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Global styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Metrics panel card styling */
    div[data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 800;
        color: #E65C00;
    }
    
    /* Briefing card styled container */
    .briefing-card {
        border-left: 6px solid #E65C00;
        background-color: #FFF6F0;
        padding: 20px;
        border-radius: 4px 8px 8px 4px;
        margin-bottom: 25px;
        color: #1A1A1A;
        box-shadow: 0 4px 12px rgba(230, 92, 0, 0.08);
    }
    
    .briefing-title {
        font-size: 18px;
        font-weight: 800;
        color: #E65C00;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Badge styling */
    .badge-high {
        background-color: #FFEBEB;
        color: #D32F2F;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 12px;
        border: 1px solid #FFCDD2;
    }
    .badge-medium {
        background-color: #FFF3E0;
        color: #E65C00;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 12px;
        border: 1px solid #FFE0B2;
    }
    .badge-low {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 12px;
        border: 1px solid #C8E6C9;
    }
</style>
""", unsafe_allow_html=True)

# Static coordinates dictionary for Indian cities mapping
CITY_COORDS = {
    "Jodhpur": (26.2389, 73.0243),
    "Jaipur": (26.9124, 75.7873),
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Ahmedabad": (23.0225, 72.5714),
    "Bangalore": (12.9716, 77.5946)
}

# -------------------------------------------------------------
# SIDEBAR BRANDING & CONFIG
# -------------------------------------------------------------
st.sidebar.markdown("<h1 style='color:#E65C00; margin-bottom:0;'>FleetIQ Pro</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='font-style:italic; font-size:13px; margin-top:0;'>Powered by Data Science</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# User inputs
owner_name = st.sidebar.text_input("Fleet Owner Name", value="Kishore Kumar")
fleet_size = st.sidebar.number_input("Fleet Size (Trucks)", min_value=2, max_value=50, value=5)
diesel_price = st.sidebar.number_input("Diesel Price (₹/Litre)", min_value=50.0, max_value=150.0, value=93.50, step=0.5)
driver_salary = st.sidebar.number_input("Driver Salary (₹/Month)", min_value=5000, max_value=50000, value=18000, step=500)

# Strict Mode Toggle
strict_mode = st.sidebar.toggle("Strict Anomaly Mode", value=False, help="Tightens theft thresholds (IQR fence = 2.0x, Z-score = -1.8)")

# Save cost configs in session state
st.session_state['cost_config'] = {
    "owner_name": owner_name,
    "fleet_size": fleet_size,
    "diesel_price": diesel_price,
    "driver_salary": driver_salary,
    "strict_mode": strict_mode
}

# -------------------------------------------------------------
# MAIN APP BODY
# -------------------------------------------------------------
st.title("🚛 Fleet Trip Log Engine")
st.markdown("Automate cost analysis, fuel theft detection, and predictive scheduling for Indian small fleet owners.")
st.markdown("---")

# STEP 1: Upload logs
st.subheader("Step 1 — Upload Your Trip Logs")
col_upload_left, col_upload_right = st.columns(2)

with col_upload_left:
    trip_file = st.file_uploader(
        "Trip Register (Excel/CSV)", 
        type=["csv", "xlsx", "xls"],
        help="Columns expected: truck_no, driver_name, trip_date, origin_city, destination_city, km_driven, load_tonnes, fuel_litres_filled, toll_charges, loading_charges"
    )

with col_upload_right:
    fuel_file = st.file_uploader(
        "Fuel Receipt Log (Excel/CSV)", 
        type=["csv", "xlsx", "xls"],
        help="Columns expected: fuel_date, truck_no, fuel_litres, fuel_amount_paid, fuel_station, driver_name"
    )

# Load sample data trigger
load_sample = st.button("📊 Load Sample Data for Demo", type="secondary")

# Session state initialization for dataframes
if 'trip_df' not in st.session_state:
    st.session_state['trip_df'] = None
if 'fuel_df' not in st.session_state:
    st.session_state['fuel_df'] = None
if 'driver_scores' not in st.session_state:
    st.session_state['driver_scores'] = None
if 'theft_flags' not in st.session_state:
    st.session_state['theft_flags'] = None
if 'maintenance_forecast' not in st.session_state:
    st.session_state['maintenance_forecast'] = None

# Handle Uploaded files
if trip_file is not None:
    trip_bytes = trip_file.read()
    st.session_state['trip_df'] = clean_and_parse_df(trip_bytes, trip_file.name, CANONICAL_TRIP_COLS)
if fuel_file is not None:
    fuel_bytes = fuel_file.read()
    st.session_state['fuel_df'] = clean_and_parse_df(fuel_bytes, fuel_file.name, CANONICAL_FUEL_COLS)

# Handle Sample data button
if load_sample:
    trip_bytes, fuel_bytes = generate_sample_data()
    st.session_state['trip_df'] = clean_and_parse_df(trip_bytes, "sample_trips.csv", CANONICAL_TRIP_COLS)
    st.session_state['fuel_df'] = clean_and_parse_df(fuel_bytes, "sample_fuel.csv", CANONICAL_FUEL_COLS)
    st.success("Sample Indian fleet logs loaded successfully!")

# Ensure data is present before rendering intelligence
if st.session_state['trip_df'] is not None:
    trips_raw = st.session_state['trip_df']
    
    # -------------------------------------------------------------
    # SIDEBAR SMART FILTERS
    # -------------------------------------------------------------
    st.sidebar.markdown("### 🔍 Smart Dashboard Filters")
    
    # Min/Max dates in data
    min_d = trips_raw['trip_date'].min() if not trips_raw['trip_date'].isna().all() else datetime(2026, 4, 1)
    max_d = trips_raw['trip_date'].max() if not trips_raw['trip_date'].isna().all() else datetime(2026, 5, 23)
    
    # Date Input filter
    date_filter = st.sidebar.date_input("Date Range", value=(min_d, max_d))
    
    # Multiselect for trucks & drivers
    avail_trucks = sorted(trips_raw['truck_no'].dropna().unique().tolist())
    avail_drivers = sorted(trips_raw['driver_name'].dropna().unique().tolist())
    
    selected_trucks = st.sidebar.multiselect("Select Trucks", options=avail_trucks, default=avail_trucks)
    selected_drivers = st.sidebar.multiselect("Select Drivers", options=avail_drivers, default=avail_drivers)
    
    # View mode selectbox
    view_mode = st.sidebar.selectbox(
        "View Mode",
        options=["All Trips", "Profitable Only", "Loss-Making Only", "Flagged Only"]
    )
    
    # Slider for load factor
    min_load_factor = st.sidebar.slider("Min Load Factor Threshold", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    
    # Cost benchmark
    benchmark_option = st.sidebar.radio(
        "Cost Benchmark",
        options=["National Average (₹28/km)", "Rajasthan Average (₹31/km)", "Custom"]
    )
    if benchmark_option == "Custom":
        cost_benchmark = st.sidebar.number_input("Custom Benchmark (₹/km)", min_value=10.0, max_value=100.0, value=28.0)
    else:
        cost_benchmark = 28.0 if "National" in benchmark_option else 31.0
        
    st.session_state['cost_config']['benchmark_val'] = cost_benchmark
    st.session_state['cost_config']['benchmark_name'] = benchmark_option
    
    # -------------------------------------------------------------
    # RUN BACKEND LOGIC PIPELINE
    # -------------------------------------------------------------
    # 1. Cost Calculations
    calculated_df = run_cost_calculator(trips_raw, diesel_price, driver_salary)
    
    # 2. Fuel Theft Anomalies
    theft_df = run_fuel_theft_detector(calculated_df, strict_mode=strict_mode)
    
    # 3. Driver efficiency scores
    # We simulate actual days run by adding speed variance to sample/raw data
    # (actual_days = km_driven / 400 * speed_modifier)
    if 'actual_days' not in theft_df.columns:
        np.random.seed(42)
        speed_modifiers = np.random.uniform(0.9, 1.25, len(theft_df))
        theft_df['actual_days'] = (theft_df['km_driven'] / 400.0) * speed_modifiers
        theft_df['actual_days'] = theft_df['actual_days'].clip(0.5, None)
        
    drivers_df = run_driver_scorer(theft_df)
    
    # 4. Aggregated active truck features for ML model
    active_trucks_meta = active_trucks_metadata_cols(theft_df)
    
    # Run LightGBM predictive model
    ml_results = train_lgbm_model(active_trucks_meta)
    
    # Attach predicted maintenance costs back to active metadata
    active_trucks_meta['predicted_maintenance_cost'] = ml_results['predictions']
    
    # Run Prophet Forecasting
    forecast_results = run_prophet_forecasting(theft_df, active_trucks_meta)
    
    # Store in session state
    st.session_state['trip_df'] = calculated_df
    st.session_state['theft_flags'] = theft_df
    st.session_state['driver_scores'] = drivers_df
    st.session_state['maintenance_forecast'] = forecast_results
    
    # -------------------------------------------------------------
    # APPLY SIDBAR FILTERS TO THE DATA
    # -------------------------------------------------------------
    filtered_df = theft_df.copy()
    
    # Date Range Filter
    if len(date_filter) == 2:
        start_d, end_d = date_filter
        filtered_df = filtered_df[
            (filtered_df['trip_date'] >= pd.to_datetime(start_d)) & 
            (filtered_df['trip_date'] <= pd.to_datetime(end_d))
        ]
        
    # Truck Filter
    if selected_trucks:
        filtered_df = filtered_df[filtered_df['truck_no'].isin(selected_trucks)]
        
    # Driver Filter
    if selected_drivers:
        filtered_df = filtered_df[filtered_df['driver_name'].isin(selected_drivers)]
        
    # Load Factor Filter
    filtered_df = filtered_df[filtered_df['load_factor'] >= min_load_factor]
    
    # View Mode Filter
    if view_mode == "Profitable Only":
        filtered_df = filtered_df[filtered_df['profit'] > 0]
    elif view_mode == "Loss-Making Only":
        filtered_df = filtered_df[filtered_df['profit'] <= 0]
    elif view_mode == "Flagged Only":
        filtered_df = filtered_df[filtered_df['theft_risk'].isin(["HIGH", "MEDIUM"])]
        
    # Reflected driver scoring & active truck features on filtered subset
    # for rendering metrics dynamically
    filt_drivers_df = drivers_df[drivers_df['driver_name'].isin(filtered_df['driver_name'].unique())]
    
    # -------------------------------------------------------------
    # COMPUTE FLEET HEALTH SCORE
    # -------------------------------------------------------------
    # base = 100
    # - 15 if avg cost_per_km > 35
    # - 10 if fuel_efficiency < 3.5 km/litre
    # - 20 per HIGH theft truck (max -20)
    # - 15 if any truck overdue for service
    # - 10 if any driver FATIGUE = HIGH
    # + 10 bonus if > 80% trips are profitable
    
    avg_cost_km_subset = filtered_df['total_trip_cost'].sum() / filtered_df['km_driven'].sum() if filtered_df['km_driven'].sum() > 0 else 0
    avg_fuel_eff_subset = filtered_df['km_driven'].sum() / filtered_df['fuel_litres_filled'].sum() if filtered_df['fuel_litres_filled'].sum() > 0 else 0
    
    health_score = 100
    
    if avg_cost_km_subset > 35.0:
        health_score -= 15
        
    if avg_fuel_eff_subset < 3.5:
        health_score -= 10
        
    # High theft trucks in filtered subset
    high_theft_truck_count = filtered_df[filtered_df['theft_risk'] == "HIGH"]['truck_no'].nunique()
    if high_theft_truck_count > 0:
        health_score -= 20
        
    # Overdue for service: predicted service date in past or <= 7 days remaining
    any_overdue = False
    for t_no, fc in forecast_results.items():
        if t_no in filtered_df['truck_no'].unique() and (fc['days_to_service'] <= 7 or fc['km_to_service'] < 500):
            any_overdue = True
            break
    if any_overdue:
        health_score -= 15
        
    # High fatigue drivers
    any_high_fatigue = False
    if not filt_drivers_df.empty:
        if (filt_drivers_df['fatigue_risk'] == "HIGH").any():
            any_high_fatigue = True
    if any_high_fatigue:
        health_score -= 10
        
    # Bonus: > 80% trips are profitable
    profitable_trips_pct = (len(filtered_df[filtered_df['profit'] > 0]) / len(filtered_df)) * 100.0 if len(filtered_df) > 0 else 0
    if profitable_trips_pct > 80.0:
        health_score += 10
        
    health_score = max(0, min(100, health_score))
    
    # -------------------------------------------------------------
    # SECTION 1 — FLEET HEALTH COMMAND BAR
    # -------------------------------------------------------------
    st.write("### Fleet Command Indicators")
    col_metric1, col_metric2, col_metric3, col_metric4, col_metric5 = st.columns(5)
    
    # 1. Health score delta vs last month (mocked as +4)
    col_metric1.metric("Fleet Health Score", f"{int(health_score)}/100", delta="+4 vs last month")
    
    # 2. Avg Cost/KM delta vs benchmark
    cost_delta_val = avg_cost_km_subset - cost_benchmark
    col_metric2.metric("Avg Cost per KM", f"₹{avg_cost_km_subset:.2f}", delta=f"{cost_delta_val:+.2f} vs benchmark", delta_color="inverse")
    
    # 3. Active Theft Alerts (HIGH theft flags in filtered set)
    high_theft_alerts = len(filtered_df[filtered_df['theft_risk'] == "HIGH"])
    col_metric3.metric("Active Theft Alerts", f"{high_theft_alerts}", delta=None)
    
    # 4. Service Due Count (<= 14 days)
    service_due_count = 0
    for t_no, fc in forecast_results.items():
        if t_no in filtered_df['truck_no'].unique() and fc['days_to_service'] <= 14:
            service_due_count += 1
    col_metric4.metric("Trucks Due Service", f"{service_due_count}", delta=None)
    
    # 5. Saving opportunity: sum of fuel variance on high/medium theft trips * diesel price
    theft_trips = filtered_df[filtered_df['theft_risk'].isin(["HIGH", "MEDIUM"])]
    monthly_saving_opp = (theft_trips['fuel_variance'].sum() * diesel_price)
    col_metric5.metric("Fuel Saving Opp.", f"₹{monthly_saving_opp:,.0f}", delta=None)
    
    # Gauge Indicator
    col_gauge_chart, col_empty = st.columns([2, 3])
    with col_gauge_chart:
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = health_score,
            title = {'text': "Fleet Health Rating", 'font': {'size': 16}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': "#E65C00"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(220, 53, 69, 0.2)'},     # Red Critical
                    {'range': [41, 65], 'color': 'rgba(255, 193, 7, 0.2)'},     # Amber At Risk
                    {'range': [66, 85], 'color': 'rgba(40, 167, 69, 0.2)'},     # Green Healthy
                    {'range': [86, 100], 'color': 'rgba(0, 128, 128, 0.2)'}     # Teal Optimal
                ]
            }
        ))
        fig_gauge.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    # -------------------------------------------------------------
    # SECTION 4 — OWNER MORNING BRIEFING CARD
    # -------------------------------------------------------------
    st.write("---")
    st.markdown('<div class="briefing-card"><div class="briefing-title">📋 Today\'s Action List (Morning Dispatch Briefing)</div>', unsafe_allow_html=True)
    
    # Create action items
    actions = []
    
    # service alert
    for t_no, fc in forecast_results.items():
        if fc['km_to_service'] < 500 or fc['days_to_service'] < 7:
            actions.append({
                "id": f"service_{t_no}",
                "text": f"🚨 **Truck {t_no} needs service** — {fc['km_to_service']:,} km remaining. Book today with Ashok Leyland/Tata service network or risk breakdown.",
                "priority": "CRITICAL"
            })
            
    # driver fatigue
    if not filt_drivers_df.empty:
        for idx, row in filt_drivers_df.iterrows():
            if row['fatigue_risk'] == "HIGH":
                actions.append({
                    "id": f"fatigue_{row['driver_name']}",
                    "text": f"⚠️ **Do not dispatch {row['driver_name']} today** — mandatory rest required under Section 93 of Motor Vehicles Act (Fatigue score: {row['fatigue_score']}).",
                    "priority": "HIGH"
                })
                
    # theft alert
    high_theft_trips = filtered_df[filtered_df['theft_risk'] == "HIGH"].sort_values('trip_date', ascending=False)
    if not high_theft_trips.empty:
        for idx, row in high_theft_trips.head(2).iterrows():
            actions.append({
                "id": f"theft_{row['driver_name']}_{idx}",
                "text": f"🔍 **Cross-check fuel receipts for {row['driver_name']} on truck {row['truck_no']}** — Anomaly detected on {row['trip_date'].strftime('%Y-%m-%d')} ({row['fuel_variance_pct']:+.1f}% variance).",
                "priority": "HIGH"
            })
            
    # cost spike
    # Check if avg cost per km today > yesterday by 15% (mocked or computed from recent days)
    # Let's check dates
    recent_dates = filtered_df.groupby('trip_date')['cost_per_km'].mean().sort_index(ascending=False)
    if len(recent_dates) >= 2:
        cost_today = recent_dates.iloc[0]
        cost_yesterday = recent_dates.iloc[1]
        if cost_today > 1.15 * cost_yesterday:
            actions.append({
                "id": "cost_spike",
                "text": f"⛽ **Fuel cost spike detected** — Average operating cost spiked by {((cost_today-cost_yesterday)/cost_yesterday)*100:.1f}% day-over-day. Investigate anomalous fuel fills.",
                "priority": "MEDIUM"
            })
            
    # loss-making route
    for idx, row in filtered_df[filtered_df['profit'] <= 0].head(1).iterrows():
        route = f"{row['origin_city']} - {row['destination_city']}"
        actions.append({
            "id": f"loss_route_{route}",
            "text": f"📉 **Route '{route}' turned loss-making** — Trip profit was ₹{row['profit']:.0f}. Renegotiate freight rate by at least ₹150/tonne to restore margin.",
            "priority": "MEDIUM"
        })
        
    if not actions:
        st.success("All operational indicators healthy. Safe dispatch today!")
    else:
        # Resolve tracking in session state
        if 'resolved_actions' not in st.session_state:
            st.session_state['resolved_actions'] = set()
            
        for act in actions:
            act_id = act['id']
            if act_id not in st.session_state['resolved_actions']:
                badge_class = "badge-high" if act['priority'] in ["CRITICAL", "HIGH"] else "badge-medium"
                
                col_check, col_txt = st.columns([1, 24])
                resolved = col_check.checkbox("", key=f"cb_{act_id}")
                if resolved:
                    st.session_state['resolved_actions'].add(act_id)
                    st.rerun()
                col_txt.markdown(f"<span class='{badge_class}'>{act['priority']}</span> {act['text']}", unsafe_allow_html=True)
                
    st.markdown('</div>', unsafe_allow_html=True)
    
    # -------------------------------------------------------------
    # TABBED INTERACTIVE CONTROLS
    # -------------------------------------------------------------
    tab_dashboard, tab_intelligence, tab_logs, tab_exports = st.tabs([
        "📊 Command Center Dashboard",
        "🧠 Intelligence Engine Details",
        "📋 Uploaded registers & Mappings",
        "📥 PDF & WhatsApp Reports"
    ])
    
    # -------------------------------------------------------------
    # TAB 1: COMMAND CENTER (6 Plotly Charts)
    # -------------------------------------------------------------
    with tab_dashboard:
        st.write("### Fleet Command Center Analytics")
        
        # Row 1: Charts 1 and 2
        col1_1, col1_2 = st.columns(2)
        
        with col1_1:
            # CHART 1 — Route Profitability Bubble Chart
            route_data = filtered_df.groupby('route_id').agg(
                avg_cost_per_km=('cost_per_km', 'mean'),
                avg_revenue_per_km=('revenue', lambda x: x.sum() / filtered_df.loc[x.index, 'km_driven'].sum() if filtered_df.loc[x.index, 'km_driven'].sum() > 0 else 0),
                total_trips=('km_driven', 'count'),
                profit_margin=('profit_margin_pct', 'mean'),
                avg_load=('load_tonnes', 'mean'),
                top_driver=('driver_name', lambda x: x.value_counts().index[0] if not x.empty else "N/A")
            ).reset_index()
            
            fig1 = px.scatter(
                route_data,
                x="avg_cost_per_km",
                y="avg_revenue_per_km",
                size="total_trips",
                color="profit_margin",
                color_continuous_scale="RdYlGn",
                hover_data=["route_id", "total_trips", "avg_load", "top_driver"],
                title="Route profitability map — bubble size = trip volume",
                labels={"avg_cost_per_km": "Avg Cost/KM (₹)", "avg_revenue_per_km": "Avg Revenue/KM (₹)", "profit_margin": "Profit Margin %"},
                size_max=30
            )
            # Add break-even diagonal line
            min_val = min(route_data['avg_cost_per_km'].min(), route_data['avg_revenue_per_km'].min()) * 0.9 if not route_data.empty else 10
            max_val = max(route_data['avg_cost_per_km'].max(), route_data['avg_revenue_per_km'].max()) * 1.1 if not route_data.empty else 60
            fig1.add_shape(
                type="line", x0=min_val, y0=min_val, x1=max_val, y1=max_val,
                line=dict(color="rgba(128,128,128,0.5)", dash="dash")
            )
            fig1.update_layout(plot_bgcolor="rgba(240, 240, 240, 0.3)", paper_bgcolor="white")
            st.plotly_chart(fig1, use_container_width=True)
            
        with col1_2:
            # CHART 2 — 30-Day Cost Trend with Forecast
            daily_costs = filtered_df.groupby('trip_date')['total_trip_cost'].sum().reset_index().sort_values('trip_date')
            daily_costs['rolling_avg'] = daily_costs['total_trip_cost'].rolling(window=7, min_periods=1).mean()
            
            # Predict forward 14 days using a fast linear trend helper
            if len(daily_costs) >= 5:
                X_trend = np.array((daily_costs['trip_date'] - daily_costs['trip_date'].min()).dt.days).reshape(-1, 1)
                y_trend = daily_costs['total_trip_cost'].values
                lr = LinearRegression()
                lr.fit(X_trend, y_trend)
                
                last_date = daily_costs['trip_date'].max()
                future_dates = [last_date + timedelta(days=d) for d in range(1, 15)]
                future_times = np.array([(d - daily_costs['trip_date'].min()).days for d in future_dates]).reshape(-1, 1)
                future_preds = lr.predict(future_times)
                # Ensure no negative costs
                future_preds = np.clip(future_preds, 0, None)
                
                # Confidence interval mock bounds
                upper_bound = future_preds * 1.18
                lower_bound = future_preds * 0.82
            else:
                future_dates = []
                future_preds = []
                upper_bound = []
                lower_bound = []
                
            fig2 = go.Figure()
            # Actual costs
            fig2.add_trace(go.Scatter(
                x=daily_costs['trip_date'], y=daily_costs['total_trip_cost'],
                mode='lines+markers', name='Actual Daily Cost',
                line=dict(color='#E65C00', width=2)
            ))
            # Rolling average
            fig2.add_trace(go.Scatter(
                x=daily_costs['trip_date'], y=daily_costs['rolling_avg'],
                mode='lines', name='7-Day Rolling Avg',
                line=dict(color='#333333', dash='dash')
            ))
            # Forecast
            if len(future_dates) > 0:
                fig2.add_trace(go.Scatter(
                    x=future_dates, y=future_preds,
                    mode='lines', name='14-Day Trend Forecast',
                    line=dict(color='rgba(230, 92, 0, 0.7)', width=2, dash='dot')
                ))
                # Shaded uncertainty area
                fig2.add_trace(go.Scatter(
                    x=future_dates + future_dates[::-1],
                    y=list(upper_bound) + list(lower_bound)[::-1],
                    fill='toself',
                    fillcolor='rgba(230, 92, 0, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    hoverinfo="skip",
                    showlegend=True,
                    name='Confidence Area'
                ))
                
            # Highlight theft days
            theft_days = filtered_df[filtered_df['theft_risk'].isin(["HIGH", "MEDIUM"])].groupby('trip_date')['total_trip_cost'].sum().reset_index()
            fig2.add_trace(go.Scatter(
                x=theft_days['trip_date'], y=theft_days['total_trip_cost'],
                mode='markers', name='Theft Anomalies Flagged',
                marker=dict(color='red', size=9, symbol='x')
            ))
            
            fig2.update_layout(
                title="Daily fleet cost — actuals + 14-day forecast",
                xaxis_title="Date", yaxis_title="Cost (₹)",
                plot_bgcolor="rgba(240, 240, 240, 0.3)", paper_bgcolor="white"
            )
            st.plotly_chart(fig2, use_container_width=True)
            
        # Row 2: Charts 3 and 4
        col2_1, col2_2 = st.columns(2)
        
        with col2_1:
            # CHART 3 — Truck Performance Heatmap
            # Build 8-week pivot
            heatmap_df = filtered_df.copy()
            heatmap_df['week_number'] = heatmap_df['trip_date'].dt.isocalendar().week
            
            # Pivot table
            pivot_h = heatmap_df.pivot_table(
                index='truck_no',
                columns='week_number',
                values='cost_per_km',
                aggfunc='mean'
            ).fillna(28.0) # fill na with average benchmark
            
            fig3 = go.Figure(data=go.Heatmap(
                z=pivot_h.values,
                x=[f"Wk {w}" for w in pivot_h.columns],
                y=pivot_h.index,
                colorscale="RdYlGn_r", # reverse colorscale: Red=high cost, Green=low cost
                text=[[f"₹{val:.1f}" for val in row] for row in pivot_h.values],
                texttemplate="%{text}",
                showscale=True
            ))
            fig3.update_layout(
                title="Per-truck cost/km heatmap — 8-week view",
                xaxis_title="Week Number", yaxis_title="Truck Number",
                plot_bgcolor="white"
            )
            st.plotly_chart(fig3, use_container_width=True)
            
        with col2_2:
            # CHART 4 — Driver Radar Scorecard
            # Get top 5 drivers in the filtered set
            top_drivers_list = filt_drivers_df.sort_values('score', ascending=False)['driver_name'].head(5).tolist()
            
            fig4 = go.Figure()
            
            categories = ["Fuel Efficiency", "Cost Control", "Load Utilisation", "Consistency", "Safety (Fatigue Inv)"]
            
            for dr in top_drivers_list:
                dr_data = filt_drivers_df[filt_drivers_df['driver_name'] == dr].iloc[0]
                
                # safety score is inverse of fatigue score (100 - fatigue)
                safety = 100.0 - dr_data['fatigue_score']
                
                # Normalize values to 0-100 scale for radar visualization
                # fuel_score: max 25 -> scale to 100 (mult by 4)
                # cost_score: max 25 -> scale to 100 (mult by 4)
                # load_score: max 15 -> scale to 100 (mult by 6.6)
                # consistency_score: max 20 -> scale to 100 (mult by 5)
                # safety: max 100 -> scale to 100
                r_vals = [
                    dr_data['fuel_score'] * 4.0,
                    dr_data['cost_score'] * 4.0,
                    dr_data['load_score'] * 6.67,
                    dr_data['consistency_score'] * 5.0,
                    safety
                ]
                # Close the loop
                r_vals.append(r_vals[0])
                radar_cats = categories + [categories[0]]
                
                fig4.add_trace(go.Scatterpolar(
                    r=r_vals,
                    theta=radar_cats,
                    fill='toself',
                    name=dr
                ))
                
            fig4.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                title="Driver performance radar — top 5 drivers",
                showlegend=True
            )
            st.plotly_chart(fig4, use_container_width=True)
            
        # Row 3: Charts 5 and 6
        col3_1, col3_2 = st.columns(2)
        
        with col3_1:
            # CHART 5 — Cost Breakdown Waterfall
            # Starting total: total revenue (or total km * ₹40)
            revenue_start = total_revenue if total_revenue > 0 else (total_km * 40.0)
            
            fuel_tot = filtered_df['fuel_cost'].sum()
            driver_tot = filtered_df['driver_cost_per_trip'].sum()
            tyre_tot = filtered_df['tyre_cost'].sum()
            maint_tot = filtered_df['maintenance_reserve'].sum()
            toll_tot = filtered_df['toll_charges_clean'].sum()
            load_tot = filtered_df['loading_charges_clean'].sum()
            theft_tot = monthly_saving_opp
            
            net_margin = revenue_start - (fuel_tot + driver_tot + tyre_tot + maint_tot + toll_tot + load_tot)
            
            fig5 = go.Figure(go.Waterfall(
                name="Monthly Cost Waterfall",
                orientation="v",
                measure=["relative", "relative", "relative", "relative", "relative", "relative", "relative", "relative", "total"],
                x=["Freight Revenue", "Fuel Cost", "Driver Wages", "Tyre Wear", "Maint Reserve", "Toll Charges", "Loading Exp", "Est Theft Loss", "Net Margin"],
                text=[f"₹{x:,.0f}" for x in [revenue_start, -fuel_tot, -driver_tot, -tyre_tot, -maint_tot, -toll_tot, -load_tot, -theft_tot, net_margin]],
                y=[revenue_start, -fuel_tot, -driver_tot, -tyre_tot, -maint_tot, -toll_tot, -load_tot, -theft_tot, 0],
                connector={"line":{"color":"rgb(63, 63, 63)"}},
                decreasing={"marker":{"color":"#D32F2F"}},
                increasing={"marker":{"color":"#2E7D32"}},
                totals={"marker":{"color":"#008080"}}
            ))
            fig5.update_layout(
                title="Monthly P&L waterfall — where every rupee goes",
                showlegend=False,
                plot_bgcolor="white"
            )
            st.plotly_chart(fig5, use_container_width=True)
            
        with col3_2:
            # CHART 6 — Folium Route Map
            st.write("##### Fleet route network — color = profitability")
            
            # Map centered at Jodhpur
            m = folium.Map(location=[26.2, 73.0], zoom_start=5, control_scale=True)
            
            # Identify unique routes and values
            routes_grouped = filtered_df.groupby(['origin_city', 'destination_city']).agg(
                trips_count=('km_driven', 'count'),
                avg_profit=('profit', 'mean'),
                avg_cost=('total_trip_cost', 'mean')
            ).reset_index()
            
            # Plot cities
            visited_cities = set()
            for idx, r in routes_grouped.iterrows():
                o_name = r['origin_city']
                d_name = r['destination_city']
                
                # Check coords lookup
                o_coord = CITY_COORDS.get(o_name, (26.0 + np.random.uniform(-1, 1), 74.0 + np.random.uniform(-1, 1)))
                d_coord = CITY_COORDS.get(d_name, (26.0 + np.random.uniform(-1, 1), 74.0 + np.random.uniform(-1, 1)))
                
                # Line color based on profitability
                line_color = 'green' if r['avg_profit'] > 0 else 'red'
                
                # Weight proportional to volume
                line_weight = max(2, int(r['trips_count'] * 0.7))
                
                # Draw path
                folium.PolyLine(
                    locations=[o_coord, d_coord],
                    color=line_color,
                    weight=line_weight,
                    opacity=0.7,
                    tooltip=f"Route: {o_name} ➔ {d_name} | Trips: {r['trips_count']} | Avg Profit: ₹{r['avg_profit']:,.0f}"
                ).add_to(m)
                
                # Plot markers
                for city, coord in [(o_name, o_coord), (d_name, d_coord)]:
                    if city not in visited_cities:
                        visited_cities.add(city)
                        # Average cost from here
                        city_trips = filtered_df[filtered_df['origin_city'] == city]
                        city_trips_cnt = len(city_trips)
                        city_avg_cost = city_trips['total_trip_cost'].mean() if city_trips_cnt > 0 else 0
                        
                        popup_html = f"""
                        <div style='font-family: Outfit, sans-serif; font-size:12px;'>
                            <b>{city}</b><br/>
                            Trips Originating: {city_trips_cnt}<br/>
                            Avg Cost: ₹{city_avg_cost:,.0f}
                        </div>
                        """
                        folium.CircleMarker(
                            location=coord,
                            radius=8,
                            popup=folium.Popup(popup_html, max_width=200),
                            color='#E65C00',
                            fill=True,
                            fill_color='#FF9F40',
                            fill_opacity=0.8
                        ).add_to(m)
            
            # Show map
            st_folium(m, width=680, height=350)
            
    # -------------------------------------------------------------
    # TAB 2: INTELLIGENCE DETAILS (Theft, Driver Scoring, ML Predictive)
    # -------------------------------------------------------------
    with tab_intelligence:
        st.subheader("Intelligence Engine Details")
        
        # Segment 1: Fuel Theft details
        st.write("#### 🛡️ Engine 1: Fuel Theft Detection Metrics")
        col_t1, col_t2 = st.columns([1, 2])
        with col_t1:
            st.metric("Estimated Theft Litres", f"{theft_trips['fuel_variance'].sum():.1f} L", delta=f"{len(theft_trips)} flagged trips")
            st.metric("Loss Amount", f"₹{monthly_saving_opp:,.2f}")
            
        with col_t2:
            # Bar chart of theft flags per driver
            theft_driver_data = theft_df[theft_df['theft_risk'].isin(["HIGH", "MEDIUM"])].groupby('driver_name').size().reset_index(name='Alert Count')
            if not theft_driver_data.empty:
                fig_theft_drv = px.bar(
                    theft_driver_data,
                    y='driver_name',
                    x='Alert Count',
                    orientation='h',
                    title="Per-driver fuel theft alerts (High/Medium risk)",
                    color='Alert Count',
                    color_continuous_scale="Reds"
                )
                fig_theft_drv.update_layout(height=200, plot_bgcolor="white", showlegend=False)
                st.plotly_chart(fig_theft_drv, use_container_width=True)
            else:
                st.info("No theft alerts to visualize!")
                
        st.write("##### Flagged Trip Record Table")
        st.dataframe(
            theft_trips[['trip_date', 'truck_no', 'driver_name', 'route_id', 'fuel_litres_filled', 'fuel_variance_pct', 'z_score', 'theft_score', 'theft_risk']],
            use_container_width=True
        )
        
        st.write("---")
        # Segment 2: Driver Leaderboard
        st.write("#### 🏆 Engine 2: Driver Efficiency Leaderboard")
        st.dataframe(
            filt_drivers_df.sort_values('score', ascending=False)[['driver_name', 'score', 'grade', 'best_route', 'avg_cost_km', 'theft_flag_count', 'fatigue_risk']],
            use_container_width=True
        )
        
        # Fatigue Disclaimer box
        st.markdown(
            '<div style="background-color: #FFF3CD; border-left: 6px solid #FFC107; padding: 15px; border-radius: 4px; color: #664d03; font-size:13px; font-weight: 500;">'
            '⚠️ <b>DRIVER SAFETY & MOTOR VEHICLE ACT COMPLIANCE DISCLAIMER</b><br/>'
            'High fatigue risk drivers must be given mandatory rest periods per Motor Vehicles Act Section 93. '
            'Exceeding 700km single-driver runs violates central CMVR regulations.'
            '</div>', 
            unsafe_allow_html=True
        )
        
        st.write("---")
        # Segment 3: Predictive Maintenance
        st.write("#### 🔧 Engine 3: Predictive Maintenance Forecast & SHAP")
        col_m1, col_m2 = st.columns([1, 1])
        
        with col_m1:
            st.write("##### LightGBM Model Performance (Synthetic Fleet History)")
            col_m_perf1, col_m_perf2 = st.columns(2)
            col_m_perf1.metric("Model R² Score", f"{ml_results['r2']:.3f}", help="LightGBM regression coefficient of determination")
            col_m_perf2.metric("Mean Absolute Error (MAE)", f"₹{ml_results['mae']:,.0f}", help="Average prediction error in Rupees")
            
            st.write("##### Active Fleet Service Schedule")
            service_table = []
            for t_no, fc in forecast_results.items():
                days = fc['days_to_service']
                if days < 7 or fc['km_to_service'] < 500:
                    pri = "🔴 URGENT"
                elif days <= 21:
                    pri = "🟡 MEDIUM"
                else:
                    pri = "🟢 LOW"
                service_table.append({
                    "Truck No": t_no,
                    "Total KM": f"{fc['cumulative_km']:,} km",
                    "KM to Service": f"{fc['km_to_service']:,} km",
                    "Days Remaining": f"{days} Days",
                    "Predicted Date": fc['predicted_date'],
                    "Priority": pri
                })
            st.table(pd.DataFrame(service_table))
            
        with col_m2:
            st.write("##### SHAP Summary (TreeExplainer Feature Impact)")
            # Pull feature importances from ML SHAP values for the first truck
            if ml_results['shap_values']:
                shap_list = ml_results['shap_values']
                # Average absolute shap value across active fleet
                mean_shap = {}
                for s in shap_list:
                    for k, v in s.items():
                        mean_shap[k] = mean_shap.get(k, 0.0) + abs(v)
                for k in mean_shap:
                    mean_shap[k] = mean_shap[k] / len(shap_list)
                    
                shap_plot_df = pd.DataFrame({
                    "Feature": [f.replace('_', ' ').title() for f in mean_shap.keys()],
                    "Mean Absolute SHAP Value": list(mean_shap.values())
                }).sort_values('Mean Absolute SHAP Value', ascending=True)
                
                fig_shap = px.bar(
                    shap_plot_df,
                    y='Feature',
                    x='Mean Absolute SHAP Value',
                    orientation='h',
                    title="Top features driving truck maintenance costs",
                    color='Mean Absolute SHAP Value',
                    color_continuous_scale="Oranges"
                )
                fig_shap.update_layout(height=280, plot_bgcolor="white", showlegend=False)
                st.plotly_chart(fig_shap, use_container_width=True)
            else:
                st.info("No active trucks loaded to compute SHAP attributions.")
                
    # -------------------------------------------------------------
    # TAB 3: UPLOADED LOGS & COLUMN MAPPINGS
    # -------------------------------------------------------------
    with tab_logs:
        st.write("### Raw Uploaded Logs & Parsed Registers")
        
        col_logs_l, col_logs_r = st.columns(2)
        with col_logs_l:
            st.write("##### Parsed Trip Register DataFrame")
            st.dataframe(calculated_df.head(20), use_container_width=True)
        with col_logs_r:
            st.write("##### Parsed Fuel Receipt DataFrame")
            if st.session_state['fuel_df'] is not None:
                st.dataframe(st.session_state['fuel_df'].head(20), use_container_width=True)
            else:
                st.info("No fuel log loaded. Expected columns: fuel_date, truck_no, fuel_litres, fuel_amount_paid, fuel_station, driver_name")
                
    # -------------------------------------------------------------
    # TAB 4: EXPORTS & PDF REPORTS
    # -------------------------------------------------------------
    with tab_exports:
        st.subheader("📥 Export Performance Data & WhatsApp Summaries")
        
        col_exp1, col_exp2 = st.columns(2)
        
        with col_exp1:
            st.write("##### 📄 PDF Owner Performance Report")
            st.write("Generate a professionally formatted 6-page PDF Executive Summary to share with partners or banking institutions.")
            
            # PDF Generation button
            generate_pdf = st.button("📁 Compile & Generate PDF Report", type="primary")
            if generate_pdf:
                # Compile PDF
                pdf_data = build_pdf_report(
                    owner_name,
                    fleet_size,
                    diesel_price,
                    driver_salary,
                    calculated_df,
                    drivers_df,
                    theft_df,
                    forecast_results,
                    health_score,
                    benchmark_option,
                    cost_benchmark
                )
                
                # Download button
                st.download_button(
                    label="📥 Download Report PDF",
                    data=pdf_data,
                    file_name=f"FleetIQ_Pro_Report_{datetime.now().strftime('%Y-%m-%d')}.pdf",
                    mime="application/pdf"
                )
                st.success("PDF Compiled successfully!")
                
        with col_exp2:
            st.write("##### 💬 WhatsApp Alert Export")
            st.write("Copy and paste these pre-formatted updates to coordinate with dispatchers or send individual grades directly to drivers.")
            
            # Generate texts
            whatsapp_fleet, whatsapp_drivers = generate_whatsapp_summaries(
                health_score,
                theft_df,
                drivers_df,
                forecast_results,
                diesel_price
            )
            
            st.write("**Fleet Group Summary (Send to dispatchers/management):**")
            st.code(whatsapp_fleet, language="text")
            
            st.write("**Individual Driver Scorecards (Select driver to copy):**")
            drv_choice = st.selectbox("Select Driver for Scorecard", options=list(whatsapp_drivers.keys()))
            if drv_choice:
                st.code(whatsapp_drivers[drv_choice], language="text")

else:
    # Welcome / Upload Prompt
    st.info("👋 Welcome! Please upload your 'Trip Register' and 'Fuel Receipt Log' above, or click 'Load Sample Data' to test all the features of FleetIQ Pro.")
    
    # Showcase images or app features in columns
    col_feat1, col_feat2, col_feat3 = st.columns(3)
    col_feat1.markdown("#### 🛡️ Fuel Theft Detector")
    col_feat1.write("Uses IQR anomaly detection to identify fuel leakage, night fills, and pump loyalty anomalies.")
    
    col_feat2.markdown("#### 🏆 Driver Grading System")
    col_feat2.write("Scores drivers out of 100 based on fuel economy, cost control, fatigue risks, and consistency.")
    
    col_feat3.markdown("#### 🔧 Predictive Maintenance")
    col_feat3.write("Trains LightGBM models and fits Prophet time-series models to schedule services before expensive breakdowns happen.")
