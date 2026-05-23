import io
import pandas as pd
import numpy as np
import chardet
import difflib
from datetime import datetime, timedelta

CANONICAL_TRIP_COLS = [
    "truck_no", "driver_name", "trip_date", "origin_city", "destination_city",
    "km_driven", "load_tonnes", "fuel_litres_filled", "toll_charges", "loading_charges",
    "trip_start_hour", "freight_rate_per_tonne"  # Added helper cols for rich features
]

CANONICAL_FUEL_COLS = [
    "fuel_date", "truck_no", "fuel_litres", "fuel_amount_paid", "fuel_station", "driver_name"
]

def detect_encoding(file_bytes):
    """Detect text file encoding using chardet."""
    result = chardet.detect(file_bytes)
    return result['encoding'] or 'utf-8'

def clean_and_parse_df(file_bytes, file_name, canonical_cols):
    """
    Detects encoding, strips blank/junk header rows, and maps columns fuzzy.
    Works for CSV and Excel.
    """
    # 1. Load raw dataframe
    if file_name.endswith('.csv'):
        encoding = detect_encoding(file_bytes)
        # Read raw first to find the true header
        try:
            raw_df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding, header=None)
        except Exception:
            raw_df = pd.read_csv(io.BytesIO(file_bytes), encoding='latin1', header=None)
    elif file_name.endswith(('.xls', '.xlsx')):
        raw_df = pd.read_excel(io.BytesIO(file_bytes), header=None)
    else:
        raise ValueError("Unsupported file format. Please upload CSV or Excel.")

    # 2. Find the header row (inspect first 10 rows for matches)
    header_idx = 0
    max_matches = -1
    
    # We want to search the first 10 rows (or len of df)
    search_limit = min(10, len(raw_df))
    for i in range(search_limit):
        row_vals = [str(x).lower().strip() for x in raw_df.iloc[i].dropna()]
        # Count matches
        matches = 0
        for val in row_vals:
            close_matches = difflib.get_close_matches(val, canonical_cols, n=1, cutoff=0.6)
            if close_matches:
                matches += 1
        if matches > max_matches:
            max_matches = matches
            header_idx = i
            
    # If no matches, fallback to row 0
    if max_matches <= 0:
        header_idx = 0

    # 3. Reload/reparse DF with the correct header
    if file_name.endswith('.csv'):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding, skiprows=header_idx)
        except Exception:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding='latin1', skiprows=header_idx)
    else:
        df = pd.read_excel(io.BytesIO(file_bytes), skiprows=header_idx)
        
    # Drop rows that are completely empty
    df = df.dropna(how='all')

    # 4. Fuzzy map column names using synonyms and difflib fallback
    SYNONYMS = {
        "truck_no": ["truck", "truck_no", "truck no", "vehicle", "vehicle_no", "vehicle no", "truck_number", "truck number", "lorry", "lorry_no", "truckno", "vehicleno"],
        "driver_name": ["driver", "driver_name", "driver name", "drivername", "chauffeur"],
        "trip_date": ["date", "trip_date", "trip date", "date_of_trip", "date of trip", "tripdate"],
        "origin_city": ["origin", "source", "from", "start_city", "start city", "origin_city", "origin city", "source city", "source_city", "origincity", "start"],
        "destination_city": ["destination", "to", "destination_city", "destination city", "dest_city", "dest city", "dest", "destinationcity", "destination_clean"],
        "km_driven": ["km", "kms", "km_driven", "km driven", "kilometers", "distance", "kms run", "kms_run", "kmrun", "kilometres"],
        "load_tonnes": ["load", "tonnes", "tons", "weight", "load_tonnes", "load tonnes", "load (tons)", "loadtonnes", "loadtons", "load (tons)"],
        "fuel_litres_filled": ["fuel", "litres", "fuel_litres", "fuel litres", "fuel_filled", "fuel filled", "liters", "diesel", "diesel_litres", "fuel_litres_filled"],
        "toll_charges": ["toll", "tolls", "toll_charges", "toll charges", "toll paid", "toll_paid", "tollcharges"],
        "loading_charges": ["loading", "loading_charges", "loading charges", "loading exp", "loading_exp", "loadingcharges", "loadingexp"],
        "fuel_date": ["fuel_date", "fuel date", "receipt_date", "receipt date", "fueldate", "receiptdate", "date"],
        "fuel_litres": ["fuel", "litres", "liters", "volume", "quantity", "qty", "fuel_litres", "fuel litres", "receipt_litres"],
        "fuel_amount_paid": ["amount", "amount paid", "amount_paid", "fuel_amount_paid", "cost", "fuel_cost", "payment", "amountpaid", "fuel amount paid"],
        "fuel_station": ["station", "station name", "station_name", "fuel_station", "fuel station", "pump", "pump station", "pump_station", "vendor", "fuelstation"]
    }
    
    col_mapping = {}
    for col in df.columns:
        col_clean = str(col).lower().strip()
        
        # Try direct synonym match
        mapped = False
        for canonical, syn_list in SYNONYMS.items():
            if col_clean in syn_list:
                col_mapping[col] = canonical
                mapped = True
                break
                
        # Fallback to fuzzy matches
        if not mapped:
            close_matches = difflib.get_close_matches(col_clean, canonical_cols, n=1, cutoff=0.6)
            if close_matches:
                col_mapping[col] = close_matches[0]
            
    df = df.rename(columns=col_mapping)
    
    # Keep only the mapped canonical columns
    mapped_cols = [c for c in df.columns if c in canonical_cols]
    df = df[mapped_cols]
    
    # Fill in missing canonical columns with NaN
    for col in canonical_cols:
        if col not in df.columns:
            df[col] = np.nan
            
    # Ensure proper data types
    numeric_cols = ["km_driven", "load_tonnes", "fuel_litres_filled", "toll_charges", "loading_charges", "trip_start_hour", "freight_rate_per_tonne"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
            
    if "trip_date" in df.columns:
        df["trip_date"] = pd.to_datetime(df["trip_date"], errors='coerce')
    if "fuel_date" in df.columns:
        df["fuel_date"] = pd.to_datetime(df["fuel_date"], errors='coerce')
        
    return df

def generate_sample_data():
    """Generates realistic, messy Indian logistics records."""
    np.random.seed(42)
    start_date = datetime(2026, 4, 1)
    
    trucks = ["MH-12-Q-4567", "HR-55-A-8910", "RJ-14-G-2345", "GJ-01-XX-9999", "KA-03-M-1111"]
    drivers = ["Rajesh Kumar", "Gurpreet Singh", "Vikram Dev", "Amit Sharma", "Satnam Singh"]
    
    routes = [
        {"origin": "Jaipur", "dest": "Delhi", "km": 270, "freight": 1200},
        {"origin": "Delhi", "dest": "Mumbai", "km": 1400, "freight": 3200},
        {"origin": "Mumbai", "dest": "Ahmedabad", "km": 530, "freight": 1800},
        {"origin": "Ahmedabad", "dest": "Jaipur", "km": 650, "freight": 1900},
        {"origin": "Delhi", "dest": "Jaipur", "km": 270, "freight": 1150}
    ]
    
    # Build 45 days of trip register
    trips_list = []
    current_date = start_date
    
    # Keep track of dates per driver to inject fatigue patterns
    driver_trips_dates = {d: [] for d in drivers}
    
    for i in range(75):  # 75 trips total
        truck = np.random.choice(trucks)
        driver = np.random.choice(drivers)
        route = np.random.choice(routes)
        
        # Determine trip date
        trip_date = current_date + timedelta(days=int(np.random.choice([0, 1, 2])))
        current_date = max(current_date, trip_date)
        
        # Load Tonnes (standard 10-tyre truck capacity is 15-20 tonnes)
        load = round(np.random.uniform(8.0, 18.0), 1)
        
        # Standard mileage based on load factor
        # load_factor = load / 15.0
        # standard: light (<0.4) -> 5.2, med (0.4-0.7) -> 4.5, heavy (>0.7) -> 3.8
        load_factor = load / 15.0
        if load_factor < 0.4:
            base_mileage = 5.2
        elif load_factor <= 0.7:
            base_mileage = 4.5
        else:
            base_mileage = 3.8
            
        expected_fuel = route["km"] / base_mileage
        
        # Fuel filled - inject some variance (theft)
        # We will make Gurpreet Singh on truck HR-55-A-8910 have 3+ theft flags!
        # And some other random variance
        variance_factor = 1.0 + np.random.normal(0, 0.05) # 5% normal variation
        
        # Force theft on Gurpreet
        is_theft = False
        if driver == "Gurpreet Singh" and truck == "HR-55-A-8910" and np.random.rand() < 0.7:
            variance_factor = 1.32  # 32% theft!
            is_theft = True
            
        fuel_filled = round(expected_fuel * variance_factor, 1)
        
        # Toll charges: standard is roughly 2.10 per km, but we introduce some real values, and leave 30% as NaN (to test estimator)
        if np.random.rand() < 0.7:
            toll = round(route["km"] * np.random.uniform(1.9, 2.3), 0)
        else:
            toll = np.nan
            
        # Loading charges
        loading = int(np.random.choice([0, 1200, 1500, 1800, 2000])) if np.random.rand() < 0.8 else np.nan
        
        # Start hour
        # Night trips: 22 to 5. Gurpreet's theft trips will be at night (23, 1, 3, etc.)
        if is_theft:
            start_hour = int(np.random.choice([22, 23, 0, 1, 2, 3, 4]))
        else:
            start_hour = int(np.random.choice(list(range(24))))
            
        # Freight rate per tonne
        freight_rate = route["freight"]
        
        trips_list.append({
            "Truck No": truck,
            "Driver Name": driver,
            "Trip Date": trip_date.strftime("%Y-%m-%d"),
            "Source": route["origin"],
            "Destination": route["dest"],
            "KM Run": route["km"],
            "Load (Tons)": load,
            "Fuel Litres": fuel_filled,
            "Toll Paid": toll,
            "Loading Exp": loading,
            "Departure Hour": start_hour,
            "Freight Rate / Ton": freight_rate
        })
        
    # Inject fatigue triggers manually
    # 1. Vikram Dev: 1 trip with km_driven > 700 in single day (Delhi-Mumbai is 1400 km, let's make a single day run of 850 km)
    # Modify trip 10
    trips_list[10]["Driver Name"] = "Vikram Dev"
    trips_list[10]["KM Run"] = 850
    trips_list[10]["Fuel Litres"] = round(850 / 4.5, 1)
    
    # 2. Rajesh Kumar: 5 consecutive days without a gap.
    # We will adjust dates of 5 trips for Rajesh Kumar to be day-after-day
    rajesh_trips = [t for t in trips_list if t["Driver Name"] == "Rajesh Kumar"]
    base_t_date = datetime(2026, 4, 10)
    for j, t in enumerate(trips_list):
        if t["Driver Name"] == "Rajesh Kumar":
            # set consecutive dates
            t["Trip Date"] = (base_t_date + timedelta(days=j)).strftime("%Y-%m-%d")
            
    # 3. Amit Sharma: 3+ trips in past 7 days each > 500km
    # Let's assign Delhi-Mumbai (1400 km) and Mumbai-Ahmedabad (530 km) to Amit Sharma in a close span
    amit_count = 0
    for t in trips_list:
        if t["Driver Name"] == "Amit Sharma":
            t["KM Run"] = int(np.random.choice([600, 750, 800]))
            t["Trip Date"] = (datetime(2026, 5, 10) + timedelta(days=amit_count)).strftime("%Y-%m-%d")
            amit_count += 1
            if amit_count >= 4:
                break
                
    # Create the DF
    trips_df = pd.DataFrame(trips_list)
    
    # Create messy header for Trips (e.g. 2 blank rows)
    messy_trips_data = []
    messy_trips_data.append([np.nan] * len(trips_df.columns))
    messy_trips_data.append(["FLEET TRIP REGISTER - MESSY EXCEL SCAN", np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
    messy_trips_data.append([np.nan] * len(trips_df.columns))
    # headers
    messy_trips_data.append(list(trips_df.columns))
    # rows
    for row in trips_df.values:
        messy_trips_data.append(list(row))
        
    messy_trips_df = pd.DataFrame(messy_trips_data)
    
    # Create Fuel Receipt Logs
    fuel_list = []
    # Fill stations
    stations = ["Jai Jawan Fuel Station", "HP Highway Services", "BPCL Highway Oasis", "Reliance Petroleum Plaza"]
    
    for idx, row in trips_df.iterrows():
        # fuel date is trip date or 1 day after
        f_date = datetime.strptime(row["Trip Date"], "%Y-%m-%d") + timedelta(hours=int(np.random.choice([0, 12, 24])))
        
        # Station loyalty anomaly: Gurpreet Singh always fills at "Jai Jawan Fuel Station" when theft occurs
        if row["Driver Name"] == "Gurpreet Singh" and row["Fuel Litres"] > (row["KM Run"] / 3.8):
            station = "Jai Jawan Fuel Station"
        else:
            station = np.random.choice(stations)
            
        fuel_list.append({
            "Receipt Date": f_date.strftime("%Y-%m-%d %H:%M"),
            "Truck No": row["Truck No"],
            "Fuel Litres": row["Fuel Litres"],
            "Amount Paid": round(row["Fuel Litres"] * 93.50, 2),
            "Station Name": station,
            "Driver": row["Driver Name"]
        })
        
    fuel_df = pd.DataFrame(fuel_list)
    
    # Create messy header for Fuel
    messy_fuel_data = []
    messy_fuel_data.append([np.nan] * len(fuel_df.columns))
    messy_fuel_data.append(["DAILY FUEL SLIP RECORDS", np.nan, np.nan, np.nan, np.nan, np.nan])
    messy_fuel_data.append(list(fuel_df.columns))
    for row in fuel_df.values:
        messy_fuel_data.append(list(row))
        
    messy_fuel_df = pd.DataFrame(messy_fuel_data)
    
    # Create buffers
    trips_csv_buffer = io.StringIO()
    messy_trips_df.to_csv(trips_csv_buffer, index=False, header=False)
    
    fuel_csv_buffer = io.StringIO()
    messy_fuel_df.to_csv(fuel_csv_buffer, index=False, header=False)
    
    return trips_csv_buffer.getvalue().encode('utf-8'), fuel_csv_buffer.getvalue().encode('utf-8')
