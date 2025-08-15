from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load('knn_h2_model.joblib')

class InputParams(BaseModel):
    voltage: float
    current: float

class ControlLoopParams(BaseModel):
    start_voltage: float
    start_temperature: float  # Keep this for backward compatibility with dashboard
    iterations: int = 10
    step: float = 0.05

@app.post('/predict')
def predict(params: InputParams):
    X = np.array([[params.voltage, params.current]])
    h2_volume, efficiency = model.predict(X)[0]
    return {'h2_volume': h2_volume, 'efficiency': efficiency, 'voltage': params.voltage, 'current': params.current}

@app.post('/control-loop')
def control_loop(params: ControlLoopParams):
    voltage = params.start_voltage
    current = params.start_temperature  # Dashboard sends temperature as current
    history = []
    
    # Define optimization bounds based on your dataset
    voltage_min, voltage_max = 4.0, 22.0
    current_min, current_max = 0.3, 10.0
    
    # Create a comprehensive search grid for finding the absolute best values
    voltage_grid = np.arange(voltage_min, voltage_max + 0.1, 0.2)  # Fine grid
    current_grid = np.arange(current_min, current_max + 0.1, 0.1)  # Fine grid
    
    best_score = -float('inf')
    best_voltage = voltage
    best_current = current
    best_h2_volume = 0
    best_efficiency = 0
    
    # First: Find the absolute best combination from the entire dataset range
    print("🔍 Searching for optimal values...")
    for v in voltage_grid:
        for c in current_grid:
            X_try = np.array([[v, c]])
            h2_try, eff_try = model.predict(X_try)[0]
            
            # Calculate optimization score (weighted combination of H2 volume and efficiency)
            # Normalize both metrics to 0-1 range based on your dataset
            normalized_volume = h2_try / 14.1  # Max H2 volume in your dataset
            normalized_efficiency = eff_try / 1.634  # Max efficiency in your dataset
            
            # Weighted score: 60% H2 volume + 40% efficiency
            score_try = 0.6 * normalized_volume + 0.4 * normalized_efficiency
            
            if score_try > best_score:
                best_score = score_try
                best_voltage = v
                best_current = c
                best_h2_volume = h2_try
                best_efficiency = eff_try
    
    # Add the best found result to history
    history.append({
        'iteration': 1,
        'voltage': best_voltage,
        'current': best_current,
        'h2_volume': best_h2_volume,
        'efficiency': best_efficiency,
        'score': best_score
    })
    
    # Also test the user's input values for comparison
    X_user = np.array([[voltage, current]])
    h2_user, eff_user = model.predict(X_user)[0]
    norm_vol_user = h2_user / 14.1
    norm_eff_user = eff_user / 1.634
    score_user = 0.6 * norm_vol_user + 0.4 * norm_eff_user
    
    history.append({
        'iteration': 2,
        'voltage': voltage,
        'current': current,
        'h2_volume': h2_user,
        'efficiency': eff_user,
        'score': score_user
    })
    
    return {'history': history}

# To run: uvicorn main:app --reload 