import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, Input, LSTM
from tensorflow.keras.models import Sequential


TICKER = "AAPL" 
# can be "MSFT","GOOGL","AMZN"
#the stock ticker symbol for Apple Inc.,used to download apples historical stock prices
HISTORY_PERIOD = "5y"
SEQUENCE_LENGTH = 60
TRAIN_SPLIT = 0.8
EPOCHS = 20
BATCH_SIZE = 32


def MarvellousFinancialTimeSeriesForecasting():
    # 1) Download historical stock prices
    data = yf.download(
        TICKER,
        period=HISTORY_PERIOD,
        auto_adjust=True,
        progress=False,
    )
    if data.empty:
        print(f"Error: No historical data was found for {TICKER}.")
        return

    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna()
    prices = close.to_numpy(dtype=np.float32).reshape(-1, 1)

    # 2) Prepare chronological training and test data
    train_end = int(len(prices) * TRAIN_SPLIT)
    if train_end <= SEQUENCE_LENGTH or len(prices) <= train_end:
        print("Error: Not enough price history to create training and test sequences.")
        return

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(prices[:train_end])
    scaled_prices = scaler.transform(prices)

    x_train = np.array(
        [
            scaled_prices[index - SEQUENCE_LENGTH : index]
            for index in range(SEQUENCE_LENGTH, train_end)
        ],
        dtype=np.float32,
    )
    y_train = scaled_prices[SEQUENCE_LENGTH:train_end]
    x_test = np.array(
        [
            scaled_prices[index - SEQUENCE_LENGTH : index]
            for index in range(train_end, len(scaled_prices))
        ],
        dtype=np.float32,
    )
    y_test = prices[train_end:]

    # 3) Build and train the LSTM model
    model = Sequential(
        [
            Input(shape=(SEQUENCE_LENGTH, 1)),
            LSTM(50, return_sequences=True),
            LSTM(50),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
    )

    # 4) Predict test prices and calculate the RMSE
    predictions = model.predict(x_test, verbose=0)
    predictions = scaler.inverse_transform(predictions)
    rmse = np.sqrt(np.mean((y_test - predictions) ** 2))
    print(f"{TICKER} test RMSE: {rmse:.2f}")

    # 5) Forecast the next price from the most recent sequence
    latest_sequence = scaled_prices[-SEQUENCE_LENGTH:].reshape(
        1, SEQUENCE_LENGTH, 1
    )
    next_price = scaler.inverse_transform(
        model.predict(latest_sequence, verbose=0)
    )[0, 0]
    print(f"Next trading-day forecast for {TICKER}: ${next_price:.2f}")

    # 6) Plot actual and predicted test prices
    test_dates = close.index[train_end:]
    plt.figure(figsize=(12, 6))
    plt.plot(test_dates, y_test.flatten(), label="Actual Price")
    plt.plot(test_dates, predictions.flatten(), label="Predicted Price")
    plt.title(f"{TICKER} Stock Price Forecast Using LSTM")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Close Price ($)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def main():
    MarvellousFinancialTimeSeriesForecasting()


if __name__ == "__main__":
    main()
