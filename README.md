# 🚀 TCS ION Product Demand Forecasting System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.13.5-blue.svg)
![Pandas](https://img.shields.io/badge/Pandas-2.3.2-orange.svg)
![Statsmodels](https://img.shields.io/badge/Statsmodels-0.14.5-green.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.7.1-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

**Advanced Time Series Forecasting for Retail Product Demand Prediction**

[📊 View Results](#-results) • [🚀 Quick Start](#-quick-start) • [📖 Documentation](#-project-overview)

</div>

---

## 📋 Table of Contents

- [🎯 Project Overview](#-project-overview)
- [✨ Key Features](#-key-features)
- [🏗️ Project Structure](#️-project-structure)
- [📊 Dataset Information](#-dataset-information)
- [🔧 Installation](#-installation)
- [🚀 Quick Start](#-quick-start)
- [🧠 Model Architecture](#-model-architecture)
- [📈 Results & Performance](#-results--performance)
- [📚 Usage Guide](#-usage-guide)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## 🎯 Project Overview

This project implements a comprehensive **Product Demand Forecasting System** for TCS ION, designed to predict retail product demand using advanced time series analysis. The system processes historical sales data to generate accurate 12-month forecasts for over 4,000 products using ARIMA (AutoRegressive Integrated Moving Average) models.

### 🎯 **Business Impact**
- **Accurate Demand Prediction**: Reduce stockouts and overstocking
- **Optimized Inventory Management**: Better supply chain efficiency
- **Data-Driven Decision Making**: Evidence-based retail strategies
- **Scalable Solution**: Handles thousands of products simultaneously

---

## ✨ Key Features

<div align="center">

| Feature | Description |
|---------|-------------|
| 📊 **Large-Scale Processing** | Handles 200,000+ data entries for 4,167 products |
| 🤖 **Advanced ML Models** | ARIMA(5,1,0) time series forecasting |
| 📈 **Comprehensive Evaluation** | MAE, RMSE, and performance analytics |
| 🎨 **Rich Visualizations** | Interactive plots and performance dashboards |
| 🔄 **Automated Pipeline** | End-to-end data processing and forecasting |
| 💾 **Export Capabilities** | CSV export for integration with other systems |
| 📱 **Jupyter Integration** | Interactive notebook environment |

</div>

---

## 🏗️ Project Structure

```
Project-tcs/
│
├── 📁 notebooks/
│   └── forecasting_system.ipynb    # Main forecasting notebook
│
├── 📁 data/
│   ├── sample_submission.csv       # Sample submission format
│   ├── test.csv                    # Test dataset
│   ├── train.csv                   # Training dataset
│   └── forecast_results.csv        # Generated forecast results
│
├── 📁 docs/
│   └── (documentation files)       # Project documentation
│
├── 📁 scripts/
│   └── (utility scripts)           # Additional utility scripts
│
├── 📄 requirements.txt             # Python dependencies
├── 📄 .gitignore                   # Git ignore rules
├── 📄 README.md                    # Project documentation
└── 📄 LICENSE                      # Project license
```

---

## 📊 Dataset Information

### 📈 **Data Specifications**
- **Total Records**: 200,000+ synthetic sales entries
- **Products**: 4,167 unique product categories
- **Time Period**: 4 years (2013-2016)
- **Frequency**: Monthly sales data
- **Features**: Product name, cost, year, month, sales volume

### 🔍 **Data Quality**
- ✅ **Duplicates Removed**: Comprehensive deduplication
- ✅ **Outliers Handled**: IQR method for anomaly detection
- ✅ **Missing Values**: Robust handling and imputation
- ✅ **Data Validation**: Statistical checks and verification

---

## 🔧 Installation

### 📋 **Prerequisites**
- Python 3.13.5 or higher
- pip package manager
- Virtual environment (recommended)

### 🚀 **Quick Setup**

```bash
# Clone the repository
git clone <repository-url>
cd Project-tcs

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter notebook
jupyter notebook notebooks/forecasting_system.ipynb
```

### 📦 **Dependencies**

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | 2.3.2 | Data manipulation and analysis |
| numpy | 2.3.2 | Numerical computations |
| matplotlib | 3.10.6 | Data visualization |
| statsmodels | 0.14.5 | ARIMA time series modeling |
| scikit-learn | 1.7.1 | Model evaluation metrics |
| jupyter | 1.1.1 | Interactive development |

---

## 🚀 Quick Start

### 1️⃣ **Data Preparation**
```python
import pandas as pd
import numpy as np

# Load and inspect data
monthly_df = pd.read_csv('data/train.csv')
print(monthly_df.head())
print(f"Dataset shape: {monthly_df.shape}")
```

### 2️⃣ **Data Cleaning & Processing**
```python
# Remove duplicates and outliers
monthly_df = monthly_df.drop_duplicates()
Q1 = monthly_df['sales'].quantile(0.25)
Q3 = monthly_df['sales'].quantile(0.75)
IQR = Q3 - Q1
monthly_df = monthly_df[~((monthly_df['sales'] < (Q1 - 1.5 * IQR)) |
                         (monthly_df['sales'] > (Q3 + 1.5 * IQR)))]
```

### 3️⃣ **Model Training & Forecasting**
```python
from statsmodels.tsa.arima.model import ARIMA

# Fit ARIMA model for each product
for product in monthly_df['product_name'].unique():
    # Prepare time series data
    # Fit ARIMA(5,1,0) model
    # Generate 12-month forecast
    pass
```

### 4️⃣ **Results Analysis**
```python
# Calculate performance metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error

mae = mean_absolute_error(actual, predicted)
rmse = np.sqrt(mean_squared_error(actual, predicted))
print(f"MAE: {mae:.2f}, RMSE: {rmse:.2f}")
```

---

## 🧠 Model Architecture

### 📊 **ARIMA Model Configuration**
```
ARIMA(p=5, d=1, q=0)
├── p=5: AutoRegressive order (5 lagged values)
├── d=1: Differencing order (first difference)
└── q=0: Moving Average order (no moving average)
```

### 🔄 **Processing Pipeline**

<div align="center">

```mermaid
graph TD
    A[Raw Data] --> B[Data Cleaning]
    B --> C[Outlier Removal]
    C --> D[Time Series Prep]
    D --> E[Train/Test Split]
    E --> F[ARIMA Model Fit]
    F --> G[Forecast Generation]
    G --> H[Performance Evaluation]
    H --> I[Results Export]
```

</div>

### 📈 **Forecasting Workflow**
1. **Data Segmentation**: Split data by product
2. **Time Series Creation**: Convert to datetime index
3. **Model Training**: Fit ARIMA model on training data
4. **Validation**: Test on holdout set
5. **Prediction**: Generate 12-month forecasts
6. **Evaluation**: Calculate performance metrics

---

## 📈 Results & Performance

### 🎯 **Overall Performance Metrics**

<div align="center">

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Total Products** | 4,167 | All products processed |
| **Average MAE** | 253.46 | Mean Absolute Error |
| **Average RMSE** | 303.36 | Root Mean Square Error |
| **Reliable Predictions** | 50% | Products with MAE ≤ median |

</div>

### 🏆 **Top Performers**

| Rank | Product | MAE | RMSE | Performance |
|------|---------|-----|------|-------------|
| 🥇 | Product 2013 | 74.13 | 88.70 | Excellent |
| 🥈 | Product XXX | XX.XX | XX.XX | Very Good |
| 🥉 | Product XXX | XX.XX | XX.XX | Very Good |

### 📊 **Performance Distribution**

```
MAE Distribution:
├── 25th percentile: 201.51
├── 50th percentile: 241.86 (median)
└── 75th percentile: 291.67

Products with MAE ≤ median: 2,084 (50.0%)
```

---

## 📚 Usage Guide

### 🔍 **Exploring the Notebook**

The main analysis is contained in `notebooks/forecasting_system.ipynb`:

1. **Section 1-2**: Data generation and inspection
2. **Section 3-4**: Data cleaning and sanitization
3. **Section 5-6**: Exploratory data analysis
4. **Section 7-8**: Model preparation and training
5. **Section 9-10**: Forecasting and evaluation
6. **Section 11**: Results visualization and export

### 📊 **Key Variables**
- `monthly_df`: Main dataset (199,093 entries)
- `product_forecasts`: Dictionary of train/test splits per product
- `fitted_models`: Dictionary of trained ARIMA models
- `forecasts`: Dictionary of generated predictions
- `results_df`: Performance metrics for all products

### 📁 **Output Files**
- `data/forecast_results.csv`: Complete forecast results
- Interactive visualizations in the notebook
- Performance reports and analytics

---

## 🤝 Contributing

We welcome contributions to improve the TCS ION Forecasting System!

### 🚀 **How to Contribute**
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### 📝 **Development Guidelines**
- Follow PEP 8 style guidelines
- Add docstrings to new functions
- Update tests for new features
- Ensure all tests pass before submitting

### 🐛 **Reporting Issues**
- Use the GitHub Issues tab
- Provide detailed description of the problem
- Include steps to reproduce the issue
- Add relevant screenshots or error messages

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

<div align="center">

**Made with ❤️ for TCS ION**

---

[⬆️ Back to Top](#-tcs-ion-product-demand-forecasting-system)

</div>