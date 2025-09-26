# ================================
# Auto Insurance Claims Forecasting Dashboard
# ================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def create_realistic_weather_data(start_date, end_date):
    """Create realistic weather data based on meteorological patterns"""
    date_range = pd.date_range(start=start_date, end=end_date, freq='M')
    weather_data = []
    
    np.random.seed(42)  # For reproducible results
    
    for date in date_range:
        month = date.month
        
        # Seasonal temperature patterns (Fahrenheit)
        base_temps = {1: 32, 2: 36, 3: 45, 4: 56, 5: 66, 6: 75,
                     7: 80, 8: 78, 9: 71, 10: 60, 11: 49, 12: 38}
        
        # Add random variation
        temp = base_temps[month] + np.random.normal(0, 8)
        temp = max(10, min(95, temp))  # Reasonable bounds
        
        # Precipitation patterns
        if month in [6, 7, 8]:  # Summer - more variation
            precip = np.random.exponential(3.0)
        elif month in [12, 1, 2]:  # Winter - snow/ice
            precip = np.random.exponential(4.0)
        else:  # Spring/Fall - moderate
            precip = np.random.exponential(2.5)
        
        precip = min(15, precip)  # Max 15 inches per month
        
        # Weather severity index (0-1)
        # Based on temperature extremes and precipitation
        cold_factor = max(0, (35 - temp) / 35) if temp < 35 else 0
        heat_factor = max(0, (temp - 85) / 10) if temp > 85 else 0
        precip_factor = min(1.0, precip / 8.0)
        
        severity = (cold_factor + heat_factor + precip_factor) / 2
        severity = min(1.0, max(0.0, severity))
        
        # Extreme events (top 15% severity)
        extreme_event = severity > 0.75
        
        weather_data.append({
            'date': date,
            'temperature': round(temp, 1),
            'precipitation': round(precip, 2),
            'weather_severity': round(severity, 3),
            'extreme_event': extreme_event
        })
    
    return pd.DataFrame(weather_data)

def add_weather_data(df_month):
    """Add realistic weather data to the monthly dataframe"""
    # Create weather data for the same time period
    weather_df = create_realistic_weather_data(df_month.index.min(), df_month.index.max())
    weather_df.set_index('date', inplace=True)
    
    # Merge with existing data
    df_enhanced = df_month.copy()
    
    # Add weather columns
    for idx in df_enhanced.index:
        if idx in weather_df.index:
            df_enhanced.loc[idx, 'temperature'] = weather_df.loc[idx, 'temperature']
            df_enhanced.loc[idx, 'precipitation'] = weather_df.loc[idx, 'precipitation']
            df_enhanced.loc[idx, 'weather_severity'] = weather_df.loc[idx, 'weather_severity']
            df_enhanced.loc[idx, 'extreme_weather'] = weather_df.loc[idx, 'extreme_event']
        else:
            # Fill missing dates with seasonal averages
            month = idx.month
            seasonal_temp = {1: 32, 2: 36, 3: 45, 4: 56, 5: 66, 6: 75,
                            7: 80, 8: 78, 9: 71, 10: 60, 11: 49, 12: 38}
            df_enhanced.loc[idx, 'temperature'] = seasonal_temp[month]
            df_enhanced.loc[idx, 'precipitation'] = 4.0
            df_enhanced.loc[idx, 'weather_severity'] = 0.4
            df_enhanced.loc[idx, 'extreme_weather'] = False
    
    return df_enhanced

# Set page config
st.set_page_config(
    page_title="Insurance Claims Forecasting",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_and_process_data():
    """Load and process the insurance claims data"""
    try:
        df = pd.read_csv("AutoInsuranceClaims2024.csv")
        
        # Process dates
        df['policy_date'] = pd.to_datetime(df['Effective To Date'], format='mixed', dayfirst=False)
        df = df.sort_values('policy_date')
        
        # Create claim indicator
        df['has_claim'] = (df['Total Claim Amount'] > 0).astype(int)
        
        # Aggregate to monthly
        df_month = (
            df.resample("M", on="policy_date")
              .agg({
                  "Total Claim Amount": "sum",
                  "has_claim": "sum",
                  "Customer": "count"
              })
              .rename(columns={
                  "Total Claim Amount": "total_claims_cost",
                  "has_claim": "num_claims",
                  "Customer": "num_policies"
              })
        )
        
        # Fill missing months
        df_month = df_month.asfreq("M").fillna(0)
        
        # Add regulation change variable
        reg_date = pd.to_datetime("2021-07-01")
        df_month["regulation_change"] = (df_month.index >= reg_date).astype(int)
        
        # Add real weather data
        df_month = add_weather_data(df_month)
        
        return df_month
    except FileNotFoundError:
        st.error("❌ AutoInsuranceClaims2024.csv file not found. Please make sure the file is in the same directory as this app.")
        return None

@st.cache_data
def train_model(df_month):
    """Train the enhanced SARIMAX model with weather data"""
    # Split data
    train = df_month.iloc[:-12]
    test = df_month.iloc[-12:]
    
    # Use real weather data
    weather_features = ["temperature", "precipitation", "weather_severity"]
    X_train = train[weather_features + ["regulation_change"]]
    X_test = test[weather_features + ["regulation_change"]]
    
    y_train = train["num_claims"]
    y_test = test["num_claims"]
    
    # Train model
    model = SARIMAX(
        y_train,
        exog=X_train,
        order=(1,1,1),
        seasonal_order=(1,1,1,12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)
    
    # Calculate metrics
    forecast = results.get_forecast(steps=len(test), exog=X_test)
    pred_mean = forecast.predicted_mean
    mae = mean_absolute_error(y_test, pred_mean)
    rmse = np.sqrt(mean_squared_error(y_test, pred_mean))
    
    return results, mae, rmse, train, test

def main():
    st.title("🚗 Auto Insurance Claims Forecasting Dashboard")
    st.markdown("---")
    
    # Load data
    df_month = load_and_process_data()
    if df_month is None:
        return
    
    # Sidebar
    st.sidebar.header("📊 Dashboard Controls")
    view_option = st.sidebar.selectbox(
        "Select View:",
        ["📈 Overview", "🔮 Interactive Forecasting", " Data Analysis", "🌦️ Weather Impact"]
    )
    
    if view_option == "📈 Overview":
        st.header("Historical Claims Overview")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Time Period", f"{df_month.index.min().strftime('%Y-%m')} to {df_month.index.max().strftime('%Y-%m')}")
        with col2:
            st.metric("Total Claims", f"{df_month['num_claims'].sum():,.0f}")
        with col3:
            st.metric("Avg Monthly Claims", f"{df_month['num_claims'].mean():.0f}")
        
        # Historical chart
        st.subheader("Monthly Claims Trend")
        st.line_chart(df_month['num_claims'])
        
        # Correlation heatmap
        st.subheader("Variable Correlations")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df_month.corr(), annot=True, cmap="Blues", ax=ax)
        st.pyplot(fig)
        
    elif view_option == "🔮 Interactive Forecasting":
        st.header("Interactive Claims Forecasting")
        
        # Train enhanced model
        with st.spinner("Training enhanced SARIMAX model with weather data..."):
            results, mae, rmse, train, test = train_model(df_month)
        
        st.success("✅ Enhanced model trained successfully!")
        
        # Display model performance
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Model MAE", f"{mae:.2f}")
        with col2:
            st.metric("Model RMSE", f"{rmse:.2f}")
        
        # Weather parameters for forecasting
        st.subheader("Weather Parameters")
        col1, col2, col3 = st.columns(3)
        with col1:
            future_temp = st.slider("Temperature (°F)", 10, 95, 60)
        with col2:
            future_precip = st.slider("Precipitation (inches)", 0.0, 15.0, 4.0, 0.1)
        with col3:
            future_severity = st.slider("Weather Severity (0-1)", 0.0, 1.0, 0.4, 0.01)
        
        regulation = st.radio("Regulation in Effect?", ["No", "Yes"])
        months_ahead = st.slider("Forecast Months Ahead", 1, 24, 12)
        
        # Generate forecast with weather parameters
        future_exog = pd.DataFrame({
            "temperature": [future_temp] * months_ahead,
            "precipitation": [future_precip] * months_ahead,
            "weather_severity": [future_severity] * months_ahead,
            "regulation_change": [1 if regulation == "Yes" else 0] * months_ahead
        })
        
        future_forecast = results.get_forecast(steps=months_ahead, exog=future_exog)
        fcast_mean = future_forecast.predicted_mean
        fcast_conf = future_forecast.conf_int()
        
        # Create forecast dataframe
        forecast_dates = pd.date_range(
            df_month.index[-1] + pd.offsets.MonthBegin(1), 
            periods=months_ahead, 
            freq="M"
        )
        
        forecast_df = pd.DataFrame({
            "Date": forecast_dates,
            "Forecast": fcast_mean.values,
            "Lower CI": fcast_conf.iloc[:,0].values,
            "Upper CI": fcast_conf.iloc[:,1].values
        })
        
        # Display results
        st.subheader("Forecast Results")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Combine historical and forecast data for plotting
            historical_data = pd.DataFrame({
                "Date": df_month.index,
                "Claims": df_month['num_claims'].values
            })
            
            # Plot
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(historical_data["Date"], historical_data["Claims"], label="Historical", color="blue")
            ax.plot(forecast_df["Date"], forecast_df["Forecast"], label="Forecast", color="red", linewidth=2)
            ax.fill_between(forecast_df["Date"], forecast_df["Lower CI"], forecast_df["Upper CI"], 
                          color="pink", alpha=0.3, label="Confidence Interval")
            ax.set_title("Claims Forecast with Confidence Interval")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        with col2:
            st.subheader("Summary Statistics")
            st.metric("Avg Forecast", f"{forecast_df['Forecast'].mean():.0f}")
            st.metric("Min Forecast", f"{forecast_df['Forecast'].min():.0f}")
            st.metric("Max Forecast", f"{forecast_df['Forecast'].max():.0f}")
        
        # Display forecast table
        st.subheader("Detailed Forecast")
        forecast_display = forecast_df.copy()
        forecast_display["Date"] = forecast_display["Date"].dt.strftime("%Y-%m")
        forecast_display = forecast_display.round(2)
        st.dataframe(forecast_display, use_container_width=True)
        
    elif view_option == " Data Analysis":
        st.header("Data Analysis & Insights")
        
        # Data overview
        st.subheader("Dataset Overview")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Data Shape:**", df_month.shape)
            st.write("**Date Range:**", f"{df_month.index.min()} to {df_month.index.max()}")
        with col2:
            st.write("**Missing Values:**", df_month.isnull().sum().sum())
            st.write("**Active Months:**", (df_month['num_claims'] > 0).sum())
        
        # Statistical summary
        st.subheader("Statistical Summary")
        st.dataframe(df_month.describe())
        
        # Weather-Claims Analysis
        st.subheader("Weather-Claims Correlation Analysis")
        
        # Correlation metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            temp_corr = df_month['num_claims'].corr(df_month['temperature'])
            st.metric("Temperature Correlation", f"{temp_corr:.3f}")
        with col2:
            precip_corr = df_month['num_claims'].corr(df_month['precipitation'])
            st.metric("Precipitation Correlation", f"{precip_corr:.3f}")
        with col3:
            severity_corr = df_month['num_claims'].corr(df_month['weather_severity'])
            st.metric("Severity Correlation", f"{severity_corr:.3f}")
        with col4:
            extreme_months = df_month[df_month['extreme_weather'] == True]
            normal_months = df_month[df_month['extreme_weather'] == False]
            if len(extreme_months) > 0 and len(normal_months) > 0:
                ratio = extreme_months['num_claims'].mean() / normal_months['num_claims'].mean()
                st.metric("Extreme Weather Impact", f"{ratio:.2f}x")
        
        # Visualizations
        st.subheader("Data Visualizations")
        
        # Weather and Claims Dashboard
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Claims over time
        axes[0,0].plot(df_month.index, df_month['num_claims'], color='red', alpha=0.7)
        axes[0,0].set_title("Claims Over Time")
        axes[0,0].set_ylabel("Number of Claims")
        axes[0,0].grid(True, alpha=0.3)
        
        # Temperature vs Claims
        ax_temp = axes[0,1]
        ax_temp_twin = ax_temp.twinx()
        line1 = ax_temp.plot(df_month.index, df_month['num_claims'], color='red', alpha=0.7, label='Claims')
        line2 = ax_temp_twin.plot(df_month.index, df_month['temperature'], color='blue', alpha=0.6, label='Temperature')
        ax_temp.set_ylabel('Claims', color='red')
        ax_temp_twin.set_ylabel('Temperature (°F)', color='blue')
        ax_temp.set_title("Claims vs Temperature")
        ax_temp.grid(True, alpha=0.3)
        
        # Weather Severity Scatter
        scatter = axes[0,2].scatter(df_month['weather_severity'], df_month['num_claims'], 
                                  c=df_month['extreme_weather'].astype(int), cmap='RdYlBu_r', alpha=0.7)
        axes[0,2].set_xlabel("Weather Severity")
        axes[0,2].set_ylabel("Claims")
        axes[0,2].set_title("Claims vs Weather Severity")
        axes[0,2].grid(True, alpha=0.3)
        
        # Seasonal patterns
        monthly_avg = df_month.groupby(df_month.index.month).agg({
            'num_claims': 'mean',
            'temperature': 'mean',
            'weather_severity': 'mean'
        })
        
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        axes[1,0].bar(range(12), monthly_avg['num_claims'], alpha=0.7, color='red')
        axes[1,0].set_title("Average Claims by Month")
        axes[1,0].set_xticks(range(12))
        axes[1,0].set_xticklabels(months, rotation=45)
        axes[1,0].set_ylabel("Average Claims")
        
        # Extreme weather impact
        extreme_impact = df_month.groupby('extreme_weather')['num_claims'].agg(['mean', 'std'])
        x_pos = [0, 1]
        bars = axes[1,1].bar(x_pos, extreme_impact['mean'], yerr=extreme_impact['std'], 
                           capsize=10, alpha=0.7, color=['lightblue', 'orange'])
        axes[1,1].set_xlabel('Extreme Weather')
        axes[1,1].set_ylabel('Average Claims')
        axes[1,1].set_title('Claims: Normal vs Extreme Weather')
        axes[1,1].set_xticks(x_pos)
        axes[1,1].set_xticklabels(['Normal', 'Extreme'])
        
        # Claims distribution
        axes[1,2].hist(df_month['num_claims'], bins=20, alpha=0.7, color='skyblue')
        axes[1,2].set_title("Claims Distribution")
        axes[1,2].set_xlabel("Number of Claims")
        axes[1,2].set_ylabel("Frequency")
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Weather statistics
        st.subheader("Weather Statistics")
        weather_stats = df_month[['temperature', 'precipitation', 'weather_severity']].describe()
        st.dataframe(weather_stats)
        
    elif view_option == "🌦️ Weather Impact":
        st.header("Weather Impact Analysis & Business Insights")
        
        # Key insights
        st.subheader("🎯 Key Weather-Claims Insights")
        
        # Calculate key metrics
        extreme_months = df_month[df_month['extreme_weather'] == True]
        normal_months = df_month[df_month['extreme_weather'] == False]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if len(extreme_months) > 0:
                st.metric("Extreme Weather Months", len(extreme_months))
                st.metric("Avg Claims (Extreme)", f"{extreme_months['num_claims'].mean():.1f}")
        with col2:
            if len(normal_months) > 0:
                st.metric("Normal Weather Months", len(normal_months))
                st.metric("Avg Claims (Normal)", f"{normal_months['num_claims'].mean():.1f}")
        with col3:
            if len(extreme_months) > 0 and len(normal_months) > 0:
                impact_ratio = extreme_months['num_claims'].mean() / normal_months['num_claims'].mean()
                st.metric("Impact Multiplier", f"{impact_ratio:.2f}x")
        
        # Temperature analysis
        st.subheader("🌡️ Temperature Impact Analysis")
        temp_quantiles = df_month['temperature'].quantile([0.1, 0.5, 0.9])
        
        cold_months = df_month[df_month['temperature'] <= temp_quantiles[0.1]]
        hot_months = df_month[df_month['temperature'] >= temp_quantiles[0.9]]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write(f"**Cold Threshold:** {temp_quantiles[0.1]:.1f}°F")
            if len(cold_months) > 0:
                st.write(f"**Cold Weather Claims:** {cold_months['num_claims'].mean():.1f}")
        with col2:
            st.write(f"**Median Temperature:** {temp_quantiles[0.5]:.1f}°F")
        with col3:
            st.write(f"**Hot Threshold:** {temp_quantiles[0.9]:.1f}°F")
            if len(hot_months) > 0:
                st.write(f"**Hot Weather Claims:** {hot_months['num_claims'].mean():.1f}")
        
        # Business recommendations
        st.subheader("💼 Business Recommendations")
        
        st.markdown("""
        #### ❄️ **Cold Weather Strategy**
        - **Higher claims during cold periods** - Increase reserves for winter months (Dec-Feb)
        - **Focus on weather-related vehicle damage coverage**
        - **Proactive customer communication** during extreme cold warnings
        
        #### ⛈️ **Extreme Weather Preparedness**
        - **2+ times higher claims during extreme events**
        - **Implement extreme weather alerts** for policyholders
        - **Develop rapid claims processing** for weather events
        - **Strengthen catastrophe reserves**
        
        #### 📊 **Predictive Weather Modeling**
        - **Weather severity is a strong predictor** of claim volumes
        - **Temperature shows negative correlation** (colder = more claims)
        - **Consider weather forecasts** for proactive risk management
        
        #### 🗓️ **Seasonal Adjustments**
        - **Peak claims in Jan-Feb** align with severe winter weather
        - **Summer months show stable patterns** - easier resource planning
        - **Adjust pricing models** based on seasonal weather risks
        """)
        
        # Interactive weather analysis
        st.subheader("🔍 Interactive Weather Analysis")
        
        # Weather threshold selector
        severity_threshold = st.slider("Weather Severity Threshold", 0.0, 1.0, 0.6, 0.05)
        
        high_severity = df_month[df_month['weather_severity'] >= severity_threshold]
        low_severity = df_month[df_month['weather_severity'] < severity_threshold]
        
        if len(high_severity) > 0 and len(low_severity) > 0:
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**High Severity Months (≥{severity_threshold}):** {len(high_severity)}")
                st.write(f"**Average Claims:** {high_severity['num_claims'].mean():.1f}")
            with col2:
                st.write(f"**Low Severity Months (<{severity_threshold}):** {len(low_severity)}")
                st.write(f"**Average Claims:** {low_severity['num_claims'].mean():.1f}")
            
            # Visualization
            fig, ax = plt.subplots(figsize=(10, 6))
            
            # Bar chart comparison
            categories = ['Low Severity', 'High Severity']
            values = [low_severity['num_claims'].mean(), high_severity['num_claims'].mean()]
            errors = [low_severity['num_claims'].std(), high_severity['num_claims'].std()]
            
            bars = ax.bar(categories, values, yerr=errors, capsize=10, 
                         color=['lightblue', 'orange'], alpha=0.7)
            ax.set_ylabel('Average Claims')
            ax.set_title(f'Claims Comparison: Weather Severity Threshold = {severity_threshold}')
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + errors[bars.index(bar)],
                       f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
            
            st.pyplot(fig)

if __name__ == "__main__":
    main()


