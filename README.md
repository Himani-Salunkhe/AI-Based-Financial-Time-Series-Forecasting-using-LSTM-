# AI-Based Financial Time Series Forecasting Using LSTM

This project uses a Long Short-Term Memory (LSTM) neural network to forecast stock prices from historical data. It downloads adjusted closing prices with `yfinance`, trains the model on the first 80% of the available history, evaluates it on the remaining 20%, and plots actual versus predicted test prices.

The script also prints the test-set root mean squared error (RMSE) and a forecast for the next trading day. It uses Apple (`AAPL`) by default and requests five years of price history.

## Requirements

- Python with a version supported by the TensorFlow version listed in `requirement.txt`
- An internet connection to download price history

## Setup

From the project directory, create and activate a virtual environment in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
```

## Run

```powershell
python .\AI_Based_Financial_Time_Series_Forecasting_using_LSTM.py
```

The program prints the test RMSE and next-day forecast, then opens a plot of actual and predicted test prices.

## Configuration

Edit the constants near the top of `AI_Based_Financial_Time_Series_Forecasting_using_LSTM.py` to change the stock ticker, history period, sequence length, training split, epochs, or batch size. For example, change `TICKER = "AAPL"` to `"MSFT"` or `"GOOGL"`.

## Notes

This is an educational example, not financial advice. Forecasts are model estimates and should not be used as the sole basis for investment decisions.
