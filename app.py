import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import warnings

warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Set page configuration
st.set_page_config(
    page_title="Pakistan Inflation Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
    }
    .prediction-positive {
        color: #ff4b4b;
        font-weight: bold;
    }
    .prediction-negative {
        color: #006400;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<h1 class="main-header">🇵🇰 Pakistan Inflation Rate Predictor</h1>', unsafe_allow_html=True)
st.markdown("""
This application analyzes historical economic data and predicts future inflation rates using machine learning models.
Explore the data, view predictions, and understand the factors driving inflation in Pakistan.
""")


# Load data
@st.cache_data
def load_data():
    data = """
Date,Oil_Price,Exchange_Rate_PKR_USD,Interest_Rate,Money_Billion,Inflation
Jul-25,64.01,282.9446617,11,41207.67951,4.1
Jun-25,65.33,283.7285909,11.66,41785.62623,3.2
May-25,59.91,282.0137814,12.24,39464.80716,3.5
Apr-25,62.01,280.9965148,12.77,38757.42795,0.3
Mar-25,67.07,280.1931203,12.39,38716.70135,0.7
Feb-25,70.1,279.6620787,12.41,37321.38561,1.5
Jan-25,73.15,278.8403143,12.74,36905.22739,2.4
Dec-24,68.1,278.4431021,13.94,37018.62871,4.1
Nov-24,68.24,277.9293265,14.82,36911.56995,4.9
Oct-24,70.45,277.7931336,15.34,36771.43449,7.2
Sep-24,68.75,277.6517547,18.34,36741.32109,6.9
Aug-24,75,278.5361699,19.04,36314.55864,9.6
Jul-24,79.11,278.5913419,19.31385907,36038.25655,11.1
Jun-24,77.38,278.3327423,20.16154323,36492.05554,12.6
May-24,78.21,278.4000018,20.77541269,34842.96418,11.8
Apr-24,83.21,278.3341368,21.04612237,34129.82138,17.3
Mar-24,79.04,277.9879676,20.74912792,33749.50575,20.7
Feb-24,75.02,278.9565241,20.46,32997.32538,23.1
Jan-24,72.3,279.3289847,20.97,32466.43759,28.3
Dec-23,71.01,281.7521263,21,32593.93099,29.7
Nov-23,77.46,280.8483079,21.10971669,31999.69083,29.2
Oct-23,84.65,280.8483079,19.87,31722.36655,26.8
Sep-23,87.96,287.8848553,20.17,31429.98828,31.4
Aug-23,79.78,304.8469135,21.07,31208.77418,27.4
Jul-23,74.07,286.3289932,21.46,30958.66778,28.3
Jun-23,68.59,286.1379334,20.36,31275.36686,29.4
May-23,70.14,285.2310229,20.17255938,29858.75477,38
Apr-23,77.23,283.5665526,20.15,29433.28189,36.4
Mar-23,72.09,283.5837614,17.98,28732.3951,35.4
Feb-23,74.32,260.5617398,17.84,27877.50745,31.5
Jan-23,75.71,267.9035954,17.09,27292.46568,27.6
Dec-22,76.45,226.2999973,16.42,27335.2108,24.5
Nov-22,84.43,223.6862237,15.78,27386.92451,23.8
Oct-22,86.61,221.1900022,15.98,27295.51679,26.6
Sep-22,84.62,228.3798505,15.22,27261.36837,23.2
Aug-22,93.76,218.9621196,15.22,26893.80505,27.3
Jul-22,100.84,239.9232246,15.01,26799.83981,24.9
Jun-22,113.77,204.624514,13.63,26798.39537,21.3
May-22,108.29,198.8466892,12.91,25633.67481,13.8
Apr-22,103.34,185.4599407,11.87,25155.23257,13.37790337
Mar-22,107.07,182.9156759,10.59,24726.56517,12.7
Feb-22,89.41,177.0538244,10.34,24176.07038,12.24404221
Jan-22,80.33,176.5536723,10.78,24210.80122,12.96243597
Dec-21,70.56,176.5225066,9.669,24719.27074,12.28169814
Nov-21,76.45,175.7469244,8.698,23932.94448,11.5
Oct-21,78.51,171.6443529,8.236,23646.40983,9.2
Sep-21,69.09,170.2997275,7.909529203,23904.15209,8.979178716
Aug-21,65.68,165.8374793,7.58343797,23523.01199,8.353519783
Jul-21,70.12,161.6292226,8.13,23565.26264,8.405968385
Jun-21,68.58,157.3316551,8.194088474,23722.36643,9.655669291
May-21,62.8,154.17823,8.12,22475.74969,10.86176628
Apr-21,59.87,153.4683855,8.018434005,22212.66124,11.1
Mar-21,60.43,152.5320317,7.696861604,21985.338,9.1
Feb-21,56.44,158.0527896,7.671923811,21682.94599,8.7
Jan-21,49.47,160,7.837876889,21429.4806,5.7
Dec-20,43.92,159.7699313,8.097568508,21604.28249,7.98
Nov-20,38.25,159.1849729,8.092228239,21063.27804,8.35
Oct-20,36.39,160.2564103,8.019631802,20811.42132,8.91
Sep-20,36.82,165.645188,7.843972974,20743.36006,9.03
Aug-20,39.37,166.3893511,7.508474971,20518.91429,8.21
Jul-20,37.44,166.9170422,8.228989024,20530.20177,9.3
Jun-20,33.81,167.8133915,9.604043493,20659.88532,8.59
May-20,18.02,162.2849724,10.23715292,19854.19552,8.23
Apr-20,15.18,160.8492842,11.24093303,19286.81553,8.52
Mar-20,31.01,165.9200265,12.69297907,19064.23146,10.24
Feb-20,49.66,154.1307028,13.0955927,18413.61573,12.4
Jan-20,56.55,154.3924656,13.75980265,18191.70453,14.56
Dec-19,58.41,154.7987616,13.84111783,18349.49434,12.63
Nov-19,54.96,155.2072016,13.84446731,17778.92797,12.67
Oct-19,53.14,155.6178027,13.6717359,17720.63914,11.04
Sep-19,55.14,156.1767921,13.51398671,17585.87816,11.38
Aug-19,53.63,156.8627451,13.09499452,17430.03635,10.49
Jul-19,56.47,159.6169194,13.25640839,17391.7318,8.38
Jun-19,54.34,162.022035,12.43066906,17459.54863,8.04
May-19,59.73,147.7541371,11.60068876,16801.40307,8.42
Apr-19,63,141.2628902,11.17629638,16482.61212,8.27
Mar-19,57.46,140.3705783,10.66627206,16523.64338,8.64
Feb-19,52.6,138.9274799,10.51234455,16321.33767,6.75
Jan-19,48,138.3125864,10.66,16201.9335,5.55
Dec-18,47.63,138.6577926,9.727755076,16352.71875,5.37
Nov-18,55.65,138.121547,9.13,16066.64883,5.66
Oct-18,65.18,132.2751323,8.81,15833.04866,6.5
Sep-18,63.54,124.1156758,8.116806834,15791.35633,5.42
Aug-18,62.64,124.0079365,7.94035909,15792.08627,6.17
Jul-18,67,123.4263145,7.721630621,15606.76347,6.66
Jun-18,62.8,121.2856277,7.44635493,15763.26836,5.67
May-18,66.16,115.446779,7.155061248,15431.48286,4.98
Apr-18,63.5,115.4601085,7.218133333,15148.61798,3.96
Mar-18,60.68,115.1675688,6.996710627,15099.89265,3.59
Feb-18,61.18,110.4484206,7.012586569,14792.52211,4.46
Jan-18,62.25,110.4240283,7.105379478,14606.13439,5.24
Dec-17,56.98,110.3022281,7.044225672,14737.60464,5.61
Nov-17,55.19,105.3962901,7.068242875,14507.57855,5.03
Oct-17,49.12,104.7339757,7.0074035,14427.17048,4.83
Sep-17,47.17,105.3296819,6.916848988,14339.76799,4.66
Aug-17,44.96,105.2631579,6.86353426,14306.36211,4.39
Jul-17,43.42,105.3185887,7.03,14170.40734,3.86
Jun-17,42.17,104.7888505,7.06736679,14394.70836,6.54
May-17,45.19,104.7559187,6.934655473,13822.467,6.36
Apr-17,47.23,104.7120419,6.897013979,13483.24336,6.91
Mar-17,46.39,104.7449461,6.929514083,13339.3705,6.14
Feb-17,49.41,104.7449461,6.954795592,13136.66106,5.04
Jan-17,48.19,104.7449461,7.087075526,13085.13376,4.53
Dec-16,47.12,104.6901173,7.001966187,13292.21032,4.08
Nov-16,41.65,104.7339757,6.84,12918.52156,4.69
Oct-16,45,104.7120419,6.961761492,12775.02151,4.19
Sep-16,40.55,104.6025105,6.90362184,12688.1841,3.23
Aug-16,40.46,104.7120419,6.815492183,12493.91545,2.8
Jul-16,40.71,104.7339757,6.952479394,12485.71085,3.17
Jun-16,43.96,104.6462955,7.15,12638.92616,3.2
"""
    df = pd.read_csv(StringIO(data))
    df['Date'] = pd.to_datetime(df['Date'], format='%b-%y')
    df = df.sort_values('Date').reset_index(drop=True)
    return df


# Feature engineering
@st.cache_data
def engineer_features(df):
    df_engineered = df.copy()
    df_engineered['Month'] = df_engineered['Date'].dt.month
    df_engineered['Year'] = df_engineered['Date'].dt.year

    # Create lag features
    df_engineered['Inflation_lag1'] = df_engineered['Inflation'].shift(1)
    df_engineered['Inflation_lag2'] = df_engineered['Inflation'].shift(2)
    df_engineered['Inflation_lag3'] = df_engineered['Inflation'].shift(3)

    # Create rolling statistics
    df_engineered['Inflation_rolling_mean_3'] = df_engineered['Inflation'].rolling(window=3).mean()
    df_engineered['Inflation_rolling_std_3'] = df_engineered['Inflation'].rolling(window=3).std()

    # Remove rows with NaN values
    df_clean = df_engineered.dropna().copy()
    return df_clean


# Train models
@st.cache_data
def train_models(df_clean):
    features = ['Oil_Price', 'Exchange_Rate_PKR_USD', 'Interest_Rate', 'Money_Billion',
                'Month', 'Inflation_lag1', 'Inflation_lag2', 'Inflation_lag3',
                'Inflation_rolling_mean_3', 'Inflation_rolling_std_3']

    X = df_clean[features]
    y = df_clean['Inflation']

    # Split data chronologically
    split_index = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    # Get test dates for plotting
    test_dates = df_clean['Date'].iloc[split_index:].reset_index(drop=True)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initialize models
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'SVR': SVR(kernel='rbf', C=1.0)
    }

    results = {}
    predictions = {}
    trained_models = {}

    for name, model in models.items():
        if name in ['SVR']:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        results[name] = {'MAE': mae, 'RMSE': rmse, 'R2': r2}
        predictions[name] = y_pred
        trained_models[name] = model

    return results, predictions, trained_models, scaler, X, features, test_dates, y_test, X_test.index


# Future prediction function
def predict_future(model, scaler, last_known_data, future_periods=6):
    future_predictions = []
    current_data = last_known_data.copy()

    for i in range(future_periods):
        if model.__class__.__name__ in ['SVR']:
            features_scaled = scaler.transform([current_data])
            pred = model.predict(features_scaled)[0]
        else:
            pred = model.predict([current_data])[0]

        future_predictions.append(pred)

        # Update lag features
        current_data[5] = current_data[6]  # lag1 = lag2
        current_data[6] = current_data[7]  # lag2 = lag3
        current_data[7] = pred  # lag3 = current prediction

        # Update rolling statistics
        current_data[8] = (current_data[5] + current_data[6] + current_data[7]) / 3
        current_data[9] = np.std([current_data[5], current_data[6], current_data[7]])

        # Simulate small changes in economic indicators
        current_data[0] *= 1.01  # Oil price
        current_data[1] *= 1.002  # Exchange rate
        current_data[2] += 0.1 if current_data[2] < 15 else -0.1  # Interest rate
        current_data[3] *= 1.005  # Money supply

    return future_predictions


# Load and process data
df = load_data()
df_clean = engineer_features(df)

# Sidebar for user controls
st.sidebar.header("🔧 Control Panel")

# Model selection
st.sidebar.subheader("Model Settings")
selected_model = st.sidebar.selectbox(
    "Choose Prediction Model",
    ["Random Forest", "Gradient Boosting", "Linear Regression", "Ridge Regression", "SVR"],
    index=0
)

# Prediction period
prediction_months = st.sidebar.slider(
    "Months to Predict",
    min_value=3,
    max_value=12,
    value=6
)

# Display raw data option
show_raw_data = st.sidebar.checkbox("Show Raw Data")

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🤖 Predictions", "📈 Analysis", "🔍 Insights"])

with tab1:
    st.markdown('<h2 class="sub-header">Data Overview</h2>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Observations", len(df))
    with col2:
        st.metric("Time Period", f"{df['Date'].min().strftime('%b %Y')} to {df['Date'].max().strftime('%b %Y')}")
    with col3:
        st.metric("Current Inflation", f"{df['Inflation'].iloc[-1]:.1f}%")
    with col4:
        st.metric("Average Inflation", f"{df['Inflation'].mean():.1f}%")

    # Key statistics
    st.subheader("Key Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    if show_raw_data:
        st.subheader("Raw Data")
        st.dataframe(df, use_container_width=True)

    # Basic charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Inflation Trend")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df['Date'], df['Inflation'], linewidth=2, color='red')
        ax.set_xlabel('Date')
        ax.set_ylabel('Inflation Rate (%)')
        ax.set_title('Pakistan Inflation Rate Over Time')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    with col2:
        st.subheader("Economic Indicators")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df['Date'], df['Oil_Price'], label='Oil Price', alpha=0.7)
        ax.plot(df['Date'], df['Exchange_Rate_PKR_USD'], label='Exchange Rate', alpha=0.7)
        ax.plot(df['Date'], df['Interest_Rate'], label='Interest Rate', alpha=0.7)
        ax.set_xlabel('Date')
        ax.set_ylabel('Values')
        ax.set_title('Key Economic Indicators')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)

with tab2:
    st.markdown('<h2 class="sub-header">Inflation Predictions</h2>', unsafe_allow_html=True)

    # Train models and get predictions
    with st.spinner('Training models and generating predictions...'):
        results, predictions, trained_models, scaler, X, features, test_dates, y_test, test_index = train_models(
            df_clean)

    # Display model performance
    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Best Model", selected_model)
    with col2:
        rmse = results[selected_model]['RMSE']
        st.metric("RMSE", f"{rmse:.4f}")
    with col3:
        r2 = results[selected_model]['R2']
        st.metric("R² Score", f"{r2:.4f}")

    # Model comparison
    st.subheader("Model Comparison")
    model_names = list(results.keys())
    rmse_scores = [results[name]['RMSE'] for name in model_names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(model_names, rmse_scores, color=['skyblue', 'lightcoral', 'lightgreen', 'gold', 'violet'])
    ax.set_ylabel('RMSE Score')
    ax.set_title('Model Performance Comparison (Lower is Better)')
    ax.set_xticklabels(model_names, rotation=45)

    # Add value labels
    for bar, score in zip(bars, rmse_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

    st.pyplot(fig)

    # Future predictions
    st.subheader("Future Inflation Predictions")

    # Get last known data
    last_known = X.iloc[-1].values
    last_date = df_clean['Date'].iloc[-1]

    # Generate future predictions
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                 periods=prediction_months, freq='MS')
    future_predictions = predict_future(trained_models[selected_model], scaler, last_known, prediction_months)

    # Display predictions in a nice format
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📅 Prediction Timeline")
        for i, (date, pred) in enumerate(zip(future_dates, future_predictions)):
            delta = pred - (future_predictions[i - 1] if i > 0 else df_clean['Inflation'].iloc[-1])
            st.metric(
                label=date.strftime('%B %Y'),
                value=f"{pred:.2f}%",
                delta=f"{delta:+.2f}%" if i > 0 else None
            )

    with col2:
        st.markdown("#### 📈 Prediction Chart")
        fig, ax = plt.subplots(figsize=(10, 6))

        # Historical data (last 12 months)
        historical_dates = df_clean['Date'].iloc[-12:]
        historical_inflation = df_clean['Inflation'].iloc[-12:]

        ax.plot(historical_dates, historical_inflation, label='Historical', linewidth=2, color='blue')
        ax.plot(future_dates, future_predictions, label='Predicted', linewidth=2, color='red', marker='o')

        ax.axvline(x=last_date, color='black', linestyle=':', alpha=0.7, label='Prediction Start')
        ax.set_xlabel('Date')
        ax.set_ylabel('Inflation Rate (%)')
        ax.set_title('Historical Data and Future Predictions')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)

with tab3:
    st.markdown('<h2 class="sub-header">Detailed Analysis</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Feature Importance")
        if hasattr(trained_models[selected_model], 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': features,
                'importance': trained_models[selected_model].feature_importances_
            }).sort_values('importance', ascending=True)

            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(feature_importance['feature'], feature_importance['importance'])
            ax.set_xlabel('Importance Score')
            ax.set_title(f'Feature Importance - {selected_model}')
            st.pyplot(fig)
        else:
            st.info("Feature importance not available for this model.")

    with col2:
        st.subheader("Correlation Matrix")
        numeric_df = df_clean.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax,
                    square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation Matrix')
        st.pyplot(fig)

    # Actual vs Predicted - FIXED VERSION
    st.subheader("Model Performance Visualization")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Actual vs Predicted scatter
    y_pred = predictions[selected_model]

    ax1.scatter(y_test.values, y_pred, alpha=0.7)
    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax1.set_xlabel('Actual Values')
    ax1.set_ylabel('Predicted Values')
    ax1.set_title('Actual vs Predicted Values')
    ax1.grid(True, alpha=0.3)

    # Residuals
    residuals = y_test.values - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.7)
    ax2.axhline(y=0, color='red', linestyle='--')
    ax2.set_xlabel('Predicted Values')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residual Plot')
    ax2.grid(True, alpha=0.3)

    st.pyplot(fig)

    # Time series comparison
    st.subheader("Time Series Comparison")
    fig, ax = plt.subplots(figsize=(12, 6))

    # Use the corrected test_dates
    ax.plot(test_dates, y_test.values, label='Actual', linewidth=2, color='blue', marker='o')
    ax.plot(test_dates, y_pred, label=f'{selected_model} Predicted', linewidth=2, color='red', linestyle='--')

    ax.set_xlabel('Date')
    ax.set_ylabel('Inflation Rate (%)')
    ax.set_title('Actual vs Predicted Inflation (Test Period)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    st.pyplot(fig)

with tab4:
    st.markdown('<h2 class="sub-header">Economic Insights</h2>', unsafe_allow_html=True)

    # Calculate insights
    current_inflation = df_clean['Inflation'].iloc[-1]
    avg_future_inflation = np.mean(future_predictions)
    inflation_trend = "increasing" if avg_future_inflation > current_inflation else "decreasing" if avg_future_inflation < current_inflation else "stable"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📊 Summary Statistics")
        st.markdown(f"""
        <div class="metric-card">
        <p><strong>Current Inflation Rate:</strong> {current_inflation:.2f}%</p>
        <p><strong>Average Predicted Inflation:</strong> {avg_future_inflation:.2f}%</p>
        <p><strong>Predicted Trend:</strong> {inflation_trend.capitalize()}</p>
        <p><strong>Prediction Horizon:</strong> {prediction_months} months</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("#### 💡 Economic Implications")

        if avg_future_inflation < 5:
            implication = "**Low inflation environment** - Potential for economic stimulus and growth-oriented policies"
            color = "prediction-negative"
        elif avg_future_inflation < 10:
            implication = "**Moderate inflation** - Stable economic conditions, balanced monetary policy"
            color = "prediction-negative"
        elif avg_future_inflation < 20:
            implication = "**High inflation** - Monetary tightening may be needed to control prices"
            color = "prediction-positive"
        else:
            implication = "**Very high inflation** - Urgent policy intervention required"
            color = "prediction-positive"

        st.markdown(f'<p class="{color}">{implication}</p>', unsafe_allow_html=True)

    # Key drivers analysis
    st.subheader("Key Inflation Drivers")

    if hasattr(trained_models[selected_model], 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': trained_models[selected_model].feature_importances_
        }).sort_values('importance', ascending=False)

        top_features = feature_importance.head(3)

        for idx, (_, row) in enumerate(top_features.iterrows()):
            feature_name = row['feature']
            importance = row['importance']

            if feature_name == 'Exchange_Rate_PKR_USD':
                explanation = "Currency depreciation increases import costs, driving inflation"
            elif feature_name == 'Oil_Price':
                explanation = "Higher oil prices increase transportation and production costs"
            elif feature_name == 'Interest_Rate':
                explanation = "Interest rates affect borrowing costs and economic activity"
            elif feature_name == 'Money_Billion':
                explanation = "Money supply growth can lead to demand-pull inflation"
            elif 'lag' in feature_name:
                explanation = "Historical inflation trends influence future expectations"
            else:
                explanation = "Significant contributor to inflation dynamics"

            st.markdown(f"""
            <div class="metric-card">
            <h4>#{idx + 1} {feature_name}</h4>
            <p><strong>Importance:</strong> {importance:.3f}</p>
            <p><strong>Impact:</strong> {explanation}</p>
            </div>
            """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with ❤️ using Streamlit | Pakistan Economic Data Analysis</p>
    <p><small>Note: Predictions are based on historical patterns and should be used as one of many tools for economic analysis.</small></p>
</div>
""", unsafe_allow_html=True)