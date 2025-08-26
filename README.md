# Hybrid LSTM-Transformer for Stock Price Prediction 📈

A deep learning model to forecast IBM stock prices by combining Bidirectional LSTMs with a Transformer Encoder layer. This project leverages historical stock data and S&P 500 index data to predict future closing prices 10 minutes ahead.

---

## 🧠 Model Architecture

This project uses a hybrid architecture to capture both short-term sequential patterns and long-range dependencies in financial time-series data.

* **Bidirectional LSTMs:** Two layers of BiLSTMs process the input sequence (60 minutes of data) from both forward and backward directions. This provides a rich, context-aware representation of the time-series at each step.

* **Transformer Encoder:** The output from the LSTMs is fed into a Transformer Encoder layer. Its core is the **multi-head self-attention mechanism**, which allows the model to dynamically weigh the importance of different past data points when making a prediction. This helps in identifying the most influential moments in the 60-minute window.

* **Custom Learning Rate:** The model is trained using a custom learning rate scheduler as described in the original "Attention Is All You Need" paper, which warms up the learning rate before gradually decaying it. This ensures more stable and effective training.

---

## ⚙️ Tech Stack & Workflow

**Technologies Used:**
* TensorFlow 2.0
* Keras
* Pandas
* NumPy
* Scikit-learn
* Matplotlib

**Project Workflow:**
1.  **Data Loading:** Ingests minute-by-minute data for IBM stock and the S&P 500 (IVE) index.
2.  **Preprocessing:** Merges the two datasets, converts S&P 500 bid/ask data into OHLC format, and handles missing values.
3.  **Data Preparation:** Splits the data chronologically (70/20/10 split for train/validation/test), scales features using `MinMaxScaler`, and applies Exponential Moving Average (EMA) smoothing to the training set.
4.  **Sequencing:** Creates input sequences of 60 past timesteps to predict the closing price 10 timesteps into the future.
5.  **Training:** Trains the hybrid model using the custom Adam optimizer and Mean Squared Error loss, with Early Stopping to prevent overfitting.
6.  **Evaluation:** Predicts prices on the unseen test set and visualizes the results against the actual prices.

---
