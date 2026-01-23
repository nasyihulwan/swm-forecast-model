from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import json
import io
import re
import os
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Water Meter Training API", version="1.0.0")

# ============================================================================
# CORS Configuration
# ============================================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def detect_data_type(df: pd.DataFrame) -> str:
    """
    Detect apakah data bulanan atau harian berdasarkan format tanggal
    Monthly: YYYY-MM (e.g., 2026-01)
    Daily: YYYY-MM-DD (e.g., 2025-12-11)
    
    Returns: 'monthly' atau 'daily'
    """
    # Ambil kolom pertama (date column)
    date_col = df.iloc[:, 0]
    
    # Skip header, ambil row pertama dengan data
    first_date = str(date_col.iloc[0]).strip()
    
    # Check format dengan regex
    # YYYY-MM-DD pattern (harian)
    if re.match(r'^\d{4}-\d{2}-\d{2}$', first_date):
        return 'daily'
    # YYYY-MM pattern (bulanan)
    elif re.match(r'^\d{4}-\d{2}$', first_date):
        return 'monthly'
    else:
        raise ValueError(
            f"Invalid date format: '{first_date}'. "
            f"Expected YYYY-MM (monthly) or YYYY-MM-DD (daily)"
        )


def validate_columns(df: pd.DataFrame):
    """
    Validasi bahwa file punya 2 kolom: date, total_m3
    """
    if len(df.columns) != 2:
        raise ValueError(
            f"Expected 2 columns (date, total_m3), got {len(df.columns)} columns"
        )
    
    # Rename untuk standarisasi
    df.columns = ['date', 'total_m3']
    
    return df


def preprocess_monthly_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert data bulanan ke format Prophet
    Input: date (YYYY-MM), total_m3
    Output: ds (datetime), y (liters)
    """
    df = validate_columns(df.copy())
    
    # Convert to datetime (auto parse YYYY-MM)
    df['ds'] = pd.to_datetime(df['date'], format='%Y-%m')
    
    # Convert m³ to liters
    df['y'] = pd.to_numeric(df['total_m3'], errors='coerce') * 1000
    
    # Remove NaN
    df = df.dropna(subset=['y'])
    
    # Sort by date
    df = df.sort_values('ds').reset_index(drop=True)
    
    print(f"   📅 Date range: {df['ds'].min().date()} to {df['ds'].max().date()}")
    print(f"   📊 Total volume: {df['y'].sum()/1000:.2f} m³")
    
    return df[['ds', 'y']]


def preprocess_daily_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert data harian ke format Prophet
    Input: date (YYYY-MM-DD), total_m3
    Output: ds (datetime), y (liters)
    """
    df = validate_columns(df.copy())
    
    # Convert to datetime
    df['ds'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
    
    # Convert m³ to liters
    df['y'] = pd.to_numeric(df['total_m3'], errors='coerce') * 1000
    
    # Remove NaN
    df = df.dropna(subset=['y'])
    
    # Sort by date
    df = df.sort_values('ds').reset_index(drop=True)
    
    print(f"   📅 Date range: {df['ds'].min().date()} to {df['ds'].max().date()}")
    print(f"   📊 Total volume: {df['y'].sum()/1000:.2f} m³")
    
    return df[['ds', 'y']]


def disaggregate_monthly_to_daily(df_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Disagregasi data bulanan ke harian dengan pola realistis
    """
    daily_data = []
    
    for idx, row in df_monthly.iterrows():
        year_month = row['ds']
        monthly_consumption_liter = row['y']
        
        # Hitung jumlah hari dalam bulan
        if idx < len(df_monthly) - 1:
            next_month = df_monthly.iloc[idx + 1]['ds']
            days_in_month = (next_month - year_month).days
        else:
            # Untuk bulan terakhir, gunakan jumlah hari real
            next_month = year_month + pd.DateOffset(months=1)
            days_in_month = (next_month - year_month).days
        
        # Rata-rata konsumsi harian
        daily_avg = monthly_consumption_liter / days_in_month
        
        # Generate data harian dengan variasi realistis
        for day in range(days_in_month):
            current_date = year_month + timedelta(days=day)
            day_of_week = current_date.dayofweek
            
            # Weekend +20%, weekday normal, dengan random noise
            if day_of_week >= 5:
                multiplier = np.random.uniform(1.1, 1.3)
            else:
                multiplier = np.random.uniform(0.9, 1.1)
            
            daily_consumption_liter = daily_avg * multiplier
            
            daily_data.append({
                'ds': current_date,
                'y': daily_consumption_liter,
                'is_weekend': 1 if day_of_week >= 5 else 0
            })
    
    return pd.DataFrame(daily_data)


def train_prophet_model(df_daily: pd.DataFrame, data_type: str):
    """
    Train Prophet model dengan data harian
    Returns: (model, forecast, metrics)
    """
    # Train-test split - untuk data sedikit, gunakan split lebih kecil
    if len(df_daily) < 30:
        # Jika data kurang dari 30 hari, gunakan semua untuk training
        train_size = len(df_daily)
        test_size = 0
    else:
        # Gunakan 80:20 split untuk data yang lebih banyak
        train_size = int(len(df_daily) * 0.8)
        test_size = len(df_daily) - train_size
    
    train_data = df_daily[:train_size].copy()
    test_data = df_daily[train_size:].copy() if test_size > 0 else pd.DataFrame()
    
    print(f"   🔀 Train/Test split: {len(train_data)}/{len(test_data)} days")
    print(f"      Train: {train_data['ds'].min().date()} to {train_data['ds'].max().date()}")
    if len(test_data) > 0:
        print(f"      Test: {test_data['ds'].min().date()} to {test_data['ds'].max().date()}")
    
    # Initialize Prophet model
    model = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True if data_type == 'monthly' else False,
        seasonality_mode='additive',
        changepoint_prior_scale=0.05
    )
    
    # Add weekend regressor
    model.add_regressor('is_weekend')
    
    # Train model
    model.fit(train_data[['ds', 'y', 'is_weekend']])
    
    # ✅ FIXED: Generate forecast 30 hari KE DEPAN dari data terakhir
    last_date_full = df_daily['ds'].max()
    
    # Buat future dataframe mulai dari hari berikutnya setelah data terakhir
    # Periods = 30 hari ke depan
    periods = 30
    
    print(f"   📅 Generating forecast:")
    print(f"      Last data date: {last_date_full.date()}")
    print(f"      Forecast periods: {periods} days into the future")
    
    # Generate future dates (mulai dari hari berikutnya)
    future_dates = pd.date_range(
        start=last_date_full + timedelta(days=1),
        periods=periods,
        freq='D'
    )
    
    future = pd.DataFrame({'ds': future_dates})
    future['is_weekend'] = future['ds'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
    
    # Predict
    forecast = model.predict(future)
    
    print(f"   ✅ Forecast generated: {len(forecast)} rows")
    print(f"      Date range: {forecast['ds'].min().date()} to {forecast['ds'].max().date()}")
    
    # Evaluate on test data
    if len(test_data) > 0:
        # Untuk evaluasi, buat prediksi pada test period
        test_future = pd.DataFrame({'ds': test_data['ds']})
        test_future['is_weekend'] = test_future['ds'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
        test_forecast = model.predict(test_future)
        
        test_evaluation = test_data.merge(test_forecast[['ds', 'yhat']], on='ds')
        
        if len(test_evaluation) > 0:
            mae = mean_absolute_error(test_evaluation['y'], test_evaluation['yhat'])
            rmse = np.sqrt(mean_squared_error(test_evaluation['y'], test_evaluation['yhat']))
            mape = mean_absolute_percentage_error(test_evaluation['y'], test_evaluation['yhat']) * 100
        else:
            mae = rmse = mape = 0
    else:
        # Tidak ada test data, gunakan training error sebagai estimasi
        train_future = pd.DataFrame({'ds': train_data['ds']})
        train_future['is_weekend'] = train_future['ds'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
        train_forecast = model.predict(train_future)
        
        train_evaluation = train_data.merge(train_forecast[['ds', 'yhat']], on='ds')
        
        if len(train_evaluation) > 0:
            mae = mean_absolute_error(train_evaluation['y'], train_evaluation['yhat'])
            rmse = np.sqrt(mean_squared_error(train_evaluation['y'], train_evaluation['yhat']))
            mape = mean_absolute_percentage_error(train_evaluation['y'], train_evaluation['yhat']) * 100
        else:
            mae = rmse = mape = 0
    
    metrics = {
        'mae': float(mae),
        'rmse': float(rmse),
        'mape': float(mape),
        'train_size': len(train_data),
        'test_size': len(test_data)
    }
    
    return model, forecast, metrics


def generate_forecast_output(forecast: pd.DataFrame, df_daily: pd.DataFrame, metrics: dict, data_type: str) -> dict:
    """
    Generate output JSON untuk Next.js
    """
    # Ambil tanggal terakhir dari data training
    last_training_date = df_daily['ds'].max()
    
    # Forecast sudah berisi 30 hari ke depan dari last_training_date
    future_predictions = forecast.copy()
    
    print(f"   📅 Last training date: {last_training_date.date()}")
    print(f"   📅 Forecast start date: {future_predictions['ds'].min().date()}")
    print(f"   📅 Forecast end date: {future_predictions['ds'].max().date()}")
    print(f"   📊 Total forecast rows: {len(future_predictions)}")
    
    # Validasi bahwa forecast dimulai setelah training date
    if future_predictions['ds'].min() <= last_training_date:
        raise ValueError(
            f"Forecast should start after last training date. "
            f"Last training: {last_training_date.date()}, "
            f"Forecast start: {future_predictions['ds'].min().date()}"
        )
    
    # Daily forecast
    daily_forecast = future_predictions[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
    daily_forecast.columns = ['date', 'volumeInLiters', 'volumeInLiters_lower', 'volumeInLiters_upper']
    daily_forecast['date'] = daily_forecast['date'].dt.strftime('%Y-%m-%d')
    
    # Weekly aggregation
    future_predictions['week'] = future_predictions['ds'].dt.to_period('W')
    weekly_forecast = future_predictions.groupby('week').agg({
        'yhat': 'sum',
        'yhat_lower': 'sum',
        'yhat_upper': 'sum'
    }).reset_index()
    weekly_forecast.columns = ['week', 'volumeInLiters', 'volumeInLiters_lower', 'volumeInLiters_upper']
    
    # Format week range (e.g., "2025-12-01/2025-12-07")
    weekly_forecast['week'] = weekly_forecast['week'].apply(
        lambda x: f"{x.start_time.strftime('%Y-%m-%d')}/{x.end_time.strftime('%Y-%m-%d')}"
    )
    
    # Monthly aggregation
    future_predictions['month'] = future_predictions['ds'].dt.to_period('M')
    monthly_forecast = future_predictions.groupby('month').agg({
        'yhat': 'sum',
        'yhat_lower': 'sum',
        'yhat_upper': 'sum'
    }).reset_index()
    monthly_forecast.columns = ['month', 'volumeInLiters', 'volumeInLiters_lower', 'volumeInLiters_upper']
    monthly_forecast['month'] = monthly_forecast['month'].astype(str)
    
    return {
        'daily': daily_forecast.to_dict('records'),
        'weekly': weekly_forecast.to_dict('records'),
        'monthly': monthly_forecast.to_dict('records'),
        'metadata': {
            'model': 'Prophet',
            'trained_on': datetime.now().strftime('%Y-%m-%d'),
            'last_data_date': last_training_date.strftime('%Y-%m-%d'),
            'prediction_date': datetime.now().strftime('%Y-%m-%d'),
            'forecast_start': future_predictions['ds'].min().strftime('%Y-%m-%d'),
            'forecast_end': future_predictions['ds'].max().strftime('%Y-%m-%d'),
            'unit': 'liters',
            'data_type': data_type,
            'metrics': metrics,
            'note': 'Use Next.js calculateTotalBill(volumeInLiters, settings) for cost calculation'
        }
    }


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    return {
        "message": "Water Meter Training API",
        "version": "1.0.0",
        "endpoints": {
            "train": "POST /api/train - Upload XLSX and train model",
            "health": "GET /health - Health check"
        },
        "templates": {
            "monthly": "date (YYYY-MM), total_m3\n2026-01, 11.3",
            "daily": "date (YYYY-MM-DD), total_m3\n2025-12-11, 11.3"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/train")
async def train_model(file: UploadFile = File(...)):
    """
    Main training endpoint
    
    Expected XLSX format:
    - Monthly: date (YYYY-MM), total_m3
    - Daily: date (YYYY-MM-DD), total_m3
    
    Example monthly:
    date, total_m3
    2026-01, 11.3
    2026-02, 15.5
    
    Example daily:
    date, total_m3
    2025-12-11, 0.5
    2025-12-12, 0.8
    """
    try:
        print("\n" + "="*60)
        print("📥 Receiving file:", file.filename)
        print("="*60)
        
        # 1. Read uploaded file
        contents = await file.read()
        df_raw = pd.read_excel(io.BytesIO(contents))
        
        print(f"✅ File loaded: {len(df_raw)} rows, {len(df_raw.columns)} columns")
        
        # 2. Detect data type
        data_type = detect_data_type(df_raw)
        print(f"📊 Data type detected: {data_type.upper()}")
        
        # 3. Preprocess based on data type
        if data_type == 'monthly':
            df_processed = preprocess_monthly_data(df_raw)
            print(f"✅ Monthly data processed: {len(df_processed)} months")
            
            # Disaggregate to daily
            print("🔄 Disaggregating to daily data...")
            df_daily = disaggregate_monthly_to_daily(df_processed)
            print(f"✅ Disaggregated to daily: {len(df_daily)} days")
        else:
            df_daily = preprocess_daily_data(df_raw)
            print(f"✅ Daily data processed: {len(df_daily)} days")
            
            # Add weekend indicator
            df_daily['is_weekend'] = df_daily['ds'].dt.dayofweek.apply(lambda x: 1 if x >= 5 else 0)
        
        # 4. Train Prophet model
        print("\n🤖 Training Prophet model...")
        model, forecast, metrics = train_prophet_model(df_daily, data_type)
        print("✅ Model training completed!")
        
        print(f"\n📊 Evaluation Metrics:")
        print(f"   - MAE: {metrics['mae']:.2f} liters/day")
        print(f"   - RMSE: {metrics['rmse']:.2f} liters/day")
        print(f"   - MAPE: {metrics['mape']:.2f}%")
        
        # 5. Generate output
        print("\n📦 Generating forecast output...")
        output = generate_forecast_output(forecast, df_daily, metrics, data_type)
        print(f"✅ Generated {len(output['daily'])} daily, {len(output['weekly'])} weekly, {len(output['monthly'])} monthly predictions")
        
        # 6. Save to file (shared with Next.js) - FIXED PATH
        # Get project root directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        
        # Create data directory if not exists
        data_dir = os.path.join(project_root, 'data')
        os.makedirs(data_dir, exist_ok=True)
        
        output_path = os.path.join(data_dir, 'forecast_output.json')
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"💾 Saved forecast to: {output_path}")
        
        # 7. Save model - FIXED PATH
        model_json = model_to_json(model)
        
        # Create models directory if not exists
        models_dir = os.path.join(project_root, 'models')
        os.makedirs(models_dir, exist_ok=True)
        
        model_path = os.path.join(models_dir, 'water_forecast_model.json')
        
        with open(model_path, 'w') as f:
            json.dump(model_json, f)
        print(f"💾 Model saved to: {model_path}")
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60 + "\n")
        
        return JSONResponse(content={
            "success": True,
            "message": "Model trained successfully",
            "data_type": data_type,
            "data_points": len(df_daily),
            "metrics": metrics,
            "forecast_summary": {
                "daily_predictions": len(output['daily']),
                "weekly_predictions": len(output['weekly']),
                "monthly_predictions": len(output['monthly'])
            },
            **output  # Return full forecast data
        })
        
    except ValueError as e:
        print(f"\n❌ Validation error: {str(e)}\n")
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}\n")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")


# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🚀 Starting Water Meter Training Server...")
    print("="*60)
    print("📍 Server URL: http://localhost:5000")
    print("📍 API Docs: http://localhost:5000/docs")
    print("📍 Health: http://localhost:5000/health")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=5000, log_level="info")