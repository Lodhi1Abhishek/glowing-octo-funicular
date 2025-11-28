from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
import pandas as pd
import joblib
import requests
import eventlet
import os
from datetime import datetime, timedelta

app = Flask(__name__, template_folder='templates')
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Load Model (Global Variable)
model = None

def load_model():
    global model
    try:
        model = joblib.load('landslide_model.pkl')
        print("✅ AI Model Loaded")
    except:
        print("⚠️ Model not found. It should be generated during build.")

# Load immediately on start
load_model()

# --- ROBUST SATELLITE DATA FETCHER ---
def get_ai_features(lat, lon):
    try:
        # 1. SETUP RETRY SESSION
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(max_retries=2) # Only 2 retries to save time
        session.mount('https://', adapter)

        # 2. FETCH RAIN (Forecast API is faster/more reliable for "recent" data)
        # Timeout set to 3.05 seconds to prevent hanging
        r_rain = session.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                'latitude': lat, 'longitude': lon,
                'daily': 'precipitation_sum', 'timezone': 'auto',
                'past_days': 7, 'forecast_days': 1
            },
            timeout=3.05 
        ).json()
        
        rain_7day = 0.0
        if 'daily' in r_rain and 'precipitation_sum' in r_rain['daily']:
            # Sum valid values only
            rain_7day = sum([x for x in r_rain['daily']['precipitation_sum'][:7] if x is not None])

        # 3. FETCH ELEVATION
        r_elev = session.get(
            "https://api.open-meteo.com/v1/elevation",
            params={'latitude': [lat, lat+0.001], 'longitude': [lon, lon]},
            timeout=3.05
        ).json()
        
        elevation = 0
        slope = 0
        if 'elevation' in r_elev:
            elevation = r_elev['elevation'][0]
            slope = abs(r_elev['elevation'][0] - r_elev['elevation'][1]) * 100

        # 4. FETCH SOIL (Fallback if ISRIC is slow)
        sand, silt, clay = 35, 35, 30 # Default averages
        try:
            r_soil = session.get(
                "https://rest.isric.org/soilgrids/v2.0/properties/query",
                params={'lat': lat, 'lon': lon, 'property': ['clay', 'sand', 'silt'], 'depth': '0-5cm', 'value': 'mean'},
                timeout=4 # Give Soil API a bit more time
            ).json()
            
            if 'properties' in r_soil:
                vals = {l['name']: l['depths'][0]['values']['mean']/10.0 for l in r_soil['properties']['layers']}
                sand = vals.get('sand', sand)
                silt = vals.get('silt', silt)
                clay = vals.get('clay', clay)
        except:
            print("⚠️ Soil API timed out, using defaults.")

        # 5. RETURN FORMATTED
        return pd.DataFrame([{
            'rain_7day': rain_7day, 'elevation': elevation, 'slope': slope,
            'sand': sand, 'silt': silt, 'clay': clay
        }])

    except Exception as e:
        print(f"❌ API Error: {e}")
        return None

# --- ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/data', methods=['POST'])
def receive_data():
    data = request.json
    
    # Run AI if GPS is valid
    if model and data.get('base_lat', 0) != 0:
        feats = get_ai_features(data['base_lat'], data['base_lng'])
        if feats is not None:
            data['landslide_risk'] = int(model.predict_proba(feats)[0][1] * 100)
    
    socketio.emit('sensor_update', data)
    return "OK", 200

@app.route('/api/check-location', methods=['POST'])
def check_location():
    data = request.json
    feats = get_ai_features(data['lat'], data['lon'])
    
    if feats is not None and model:
        risk = int(model.predict_proba(feats)[0][1] * 100)
        return jsonify({"risk_score": risk, "features": feats.iloc[0].to_dict()})
    
    return jsonify({"error": "Analysis Failed"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    socketio.run(app, host='0.0.0.0', port=port)