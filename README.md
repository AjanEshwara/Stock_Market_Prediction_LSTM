# Apple Stock Price Prediction Using LSTM

A deep learning project that forecasts Apple Inc. (AAPL) opening prices using a Long Short-Term Memory (LSTM) network trained on five years of historical data.

## Overview

Stock prices are sequential and noisy, which makes them a useful test case for recurrent neural networks. This project trains an LSTM to learn patterns from 50-day price windows and predict the next day's opening price.

The goal is educational: to explore how sequence models handle financial time series, measure their accuracy honestly, and understand their limits.

## Dataset

- **Source:** `https://uk.finance.yahoo.com/quote/AAPL/history/?googsrc=ai-uk&period1=1639507140&period2=1797273527`
- **Time span:** 5 years of historical AAPL data
- **Features:** Date, Open, High, Low, Close, Volume
- **Target:** Opening price
- **Input window:** 50 trading days

## Approach

1. Load and clean the data, checking for missing values and duplicates.
2. Convert dates and sort the data chronologically.
3. Scale closing prices to 0–1 with `MinMaxScaler`.
4. Build 50-day sliding windows to predict the next day's price.
5. Split the data chronologically into train and test sets without shuffling.
6. Train a stacked LSTM for 200 epochs.
7. Inverse-transform predictions and actual prices back to dollars.
8. Evaluate with R², RMSE, MAE, and MAPE.

## Model Configuration

| Parameter | Value |
|---|---|
| Sequence length | 50 days |
| Epochs | 200 |
| Loss function | Mean Squared Error |
| Optimizer | Adam |
| Output | Next-day opening price |

## Results

| Metric | Value |
|---|---|
| R² Score | 0.906 |
| RMSE | $3.25 |
| MAE | $2.68 |
| MAPE | 1.65% |

The model explains about 90.6% of the variance in the test set. On average, predictions are within about $2.68 of the actual closing price, or about 1.65%.

## Visualizations

- Historical opening price over time
- Training and validation loss
- Predicted vs. actual prices on the test set
- Residual error distribution

## How to Run

```bash
git clone https://github.com/AjanEshwara/Stock_Market_Prediction_LSTM.git
cd Stock_Market_Prediction_LSTM
pip install -r requirements.txt
jupyter notebook
```

Open the notebook and run the cells in order. Keep `AAPL_data.csv` in the project directory.


## Limitations

- The model uses only historical prices and ignores news, earnings, and macroeconomic events.
- A low test error does not guarantee future performance.
- The evaluation covers one stock over one time period.
- This project is for educational purposes and is not financial advice.

## Future Work

- Add technical indicators such as RSI, MACD, and moving averages.
- Compare LSTM against GRU, Transformer, and ARIMA models.
- Add sentiment and multivariate inputs.
- Use walk-forward validation for more realistic testing.

## Tech Stack

Python, NumPy, Pandas, Matplotlib, Scikit-learn, TensorFlow/Keras
