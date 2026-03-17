# ============================================
# ML-based Water Extent Prediction Project
# ============================================

# STEP 1 - Import all libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

print("✅ Step 1 Done: Libraries imported!")

# ============================================
# STEP 2 - Create Sample Dataset
# (Simulates real water extent data 2000-2023)
# ============================================

np.random.seed(42)
years = list(range(2000, 2024))
months = list(range(1, 13))

data = []
for year in years:
    for month in months:
        # Simulate seasonal patterns
        seasonal = np.sin(2 * np.pi * month / 12) * 50
        trend = -0.5 * (year - 2000)  # slight decrease over years
        rainfall = np.random.uniform(50, 300)
        temperature = 25 + np.random.uniform(-5, 5) + seasonal * 0.1
        water_extent = 500 + seasonal + trend + (rainfall * 0.3) + np.random.normal(0, 10)

        data.append({
            'year': year,
            'month': month,
            'rainfall_mm': round(rainfall, 2),
            'temperature_c': round(temperature, 2),
            'water_extent_km2': round(max(water_extent, 100), 2)
        })

df = pd.DataFrame(data)
df.to_csv('water_data.csv', index=False)

print("✅ Step 2 Done: Dataset created with", len(df), "rows!")
print("\n📊 First 5 rows of your data:")
print(df.head())
print("\n📈 Dataset Summary:")
print(df.describe())

# ============================================
# STEP 3 - Data Preprocessing
# ============================================

# Check for missing values
print("\n🔍 Missing Values Check:")
print(df.isnull().sum())

# Create new features
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
df['year_normalized'] = (df['year'] - df['year'].min()) / (df['year'].max() - df['year'].min())

print("\n✅ Step 3 Done: Data preprocessed!")

# ============================================
# STEP 4 - Visualize the Data
# ============================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Water Extent Analysis Dashboard', fontsize=16, fontweight='bold')

# Plot 1 - Water Extent over time
yearly_avg = df.groupby('year')['water_extent_km2'].mean()
axes[0, 0].plot(yearly_avg.index, yearly_avg.values, color='#2196F3', linewidth=2, marker='o', markersize=4)
axes[0, 0].set_title('Average Water Extent Per Year')
axes[0, 0].set_xlabel('Year')
axes[0, 0].set_ylabel('Water Extent (km²)')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].fill_between(yearly_avg.index, yearly_avg.values, alpha=0.2, color='#2196F3')

# Plot 2 - Seasonal Pattern
monthly_avg = df.groupby('month')['water_extent_km2'].mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
axes[0, 1].bar(month_names, monthly_avg.values, color='#4CAF50', alpha=0.8, edgecolor='white')
axes[0, 1].set_title('Seasonal Water Extent Pattern')
axes[0, 1].set_xlabel('Month')
axes[0, 1].set_ylabel('Avg Water Extent (km²)')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Plot 3 - Rainfall vs Water Extent
axes[1, 0].scatter(df['rainfall_mm'], df['water_extent_km2'], alpha=0.3, color='#9C27B0', s=10)
axes[1, 0].set_title('Rainfall vs Water Extent')
axes[1, 0].set_xlabel('Rainfall (mm)')
axes[1, 0].set_ylabel('Water Extent (km²)')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4 - Temperature vs Water Extent
axes[1, 1].scatter(df['temperature_c'], df['water_extent_km2'], alpha=0.3, color='#FF5722', s=10)
axes[1, 1].set_title('Temperature vs Water Extent')
axes[1, 1].set_xlabel('Temperature (°C)')
axes[1, 1].set_ylabel('Water Extent (km²)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('water_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Step 4 Done: Charts saved as water_analysis.png!")

# ============================================
# STEP 5 - Prepare Data for ML
# ============================================

features = ['year', 'month', 'rainfall_mm', 'temperature_c', 'month_sin', 'month_cos', 'year_normalized']
target = 'water_extent_km2'

X = df[features]
y = df[target]

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n✅ Step 5 Done: Data split!")
print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples:  {len(X_test)}")

# ============================================
# STEP 6 - Train ML Models
# ============================================

# Model 1 - Linear Regression (simple)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_predictions = lr_model.predict(X_test)

lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_r2 = r2_score(y_test, lr_predictions)

print(f"\n📊 Linear Regression Results:")
print(f"   MAE  (lower is better): {lr_mae:.2f} km²")
print(f"   R²   (higher is better): {lr_r2:.4f}")

# Model 2 - Random Forest (powerful)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_r2 = r2_score(y_test, rf_predictions)

print(f"\n🌲 Random Forest Results:")
print(f"   MAE  (lower is better): {rf_mae:.2f} km²")
print(f"   R²   (higher is better): {rf_r2:.4f}")

# ============================================
# STEP 7 - Visualize Model Results
# ============================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('ML Model Performance', fontsize=14, fontweight='bold')

# Actual vs Predicted - Linear Regression
axes[0].scatter(y_test, lr_predictions, alpha=0.5, color='#2196F3', s=20)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[0].set_title(f'Linear Regression\nR² = {lr_r2:.4f}')
axes[0].set_xlabel('Actual Water Extent (km²)')
axes[0].set_ylabel('Predicted Water Extent (km²)')
axes[0].grid(True, alpha=0.3)

# Actual vs Predicted - Random Forest
axes[1].scatter(y_test, rf_predictions, alpha=0.5, color='#4CAF50', s=20)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
axes[1].set_title(f'Random Forest\nR² = {rf_r2:.4f}')
axes[1].set_xlabel('Actual Water Extent (km²)')
axes[1].set_ylabel('Predicted Water Extent (km²)')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_performance.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Step 7 Done: Model performance chart saved!")

# ============================================
# STEP 8 - Predict Future Water Extent
# ============================================

print("\n🔮 Predicting Water Extent for 2024-2026...")

future_data = []
for year in [2024, 2025, 2026]:
    for month in range(1, 13):
        seasonal = np.sin(2 * np.pi * month / 12) * 50
        future_data.append({
            'year': year,
            'month': month,
            'rainfall_mm': 150,
            'temperature_c': 25 + seasonal * 0.1,
            'month_sin': np.sin(2 * np.pi * month / 12),
            'month_cos': np.cos(2 * np.pi * month / 12),
            'year_normalized': (year - 2000) / 23
        })

future_df = pd.DataFrame(future_data)
future_df['predicted_water_extent_km2'] = rf_model.predict(future_df[features]).round(2)
future_df['month_name'] = future_df['month'].apply(lambda x: month_names[x-1])

# Plot future predictions
fig, ax = plt.subplots(figsize=(14, 6))
colors = {'2024': '#2196F3', '2025': '#4CAF50', '2026': '#FF5722'}

for year in [2024, 2025, 2026]:
    year_data = future_df[future_df['year'] == year]
    ax.plot(range(1, 13), year_data['predicted_water_extent_km2'],
            marker='o', linewidth=2, markersize=6,
            label=str(year), color=colors[str(year)])

ax.set_title('🌊 Predicted Water Extent 2024-2026', fontsize=14, fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Predicted Water Extent (km²)')
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('future_predictions.png', dpi=150, bbox_inches='tight')
plt.show()

future_df[['year', 'month_name', 'predicted_water_extent_km2']].to_csv('future_predictions.csv', index=False)
print("✅ Step 8 Done: Future predictions saved!")

# ============================================
# STEP 9 - Feature Importance
# ============================================

feature_importance = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(feature_importance['feature'], feature_importance['importance'],
               color=['#2196F3', '#4CAF50', '#FF5722', '#9C27B0', '#FF9800', '#00BCD4', '#F44336'])
ax.set_title('Feature Importance\n(Which factors affect water extent most?)', fontweight='bold')
ax.set_xlabel('Importance Score')
ax.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Step 9 Done: Feature importance chart saved!")

# ============================================
# FINAL SUMMARY
# ============================================

print("\n" + "="*50)
print("🎉 PROJECT COMPLETE! SUMMARY:")
print("="*50)
print(f"📊 Dataset: {len(df)} records (2000-2023)")
print(f"🤖 Models trained: Linear Regression + Random Forest")
print(f"📈 Best model R² score: {max(lr_r2, rf_r2):.4f}")
print(f"🔮 Predictions made for: 2024, 2025, 2026")
print(f"\n📁 Files saved:")
print(f"   ✅ water_data.csv")
print(f"   ✅ water_analysis.png")
print(f"   ✅ model_performance.png")
print(f"   ✅ future_predictions.png")
print(f"   ✅ future_predictions.csv")
print(f"   ✅ feature_importance.png")
print("="*50)