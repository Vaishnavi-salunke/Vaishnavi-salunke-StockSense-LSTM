# 📈 StockSense-LSTM: AI-Powered Stock Price Prediction Dashboard

An end-to-end machine learning project that predicts stock prices using LSTM (Long Short-Term Memory) neural networks and provides an interactive dashboard for visualization and insights.


## 👩‍💻 Author

**Vaishnavi Salunke**
AI & Data Science Enthusiast
📧 [vaishnavisalunke89@gmail.com](mailto:vaishnavisalunke89@gmail.com)
🔗 LinkedIn: https://www.linkedin.com/in/vaishnavi-salunke19/


## 📌 Project Overview

StockSense-LSTM is a deep learning-based system designed to analyze historical stock market data and predict future stock prices.

The project uses LSTM, a type of recurrent neural network (RNN), which is highly effective for time series forecasting because it can learn patterns over sequences of data.

An interactive dashboard built with Streamlit allows users to upload datasets, view trends, and generate predictions in real time.

---

## ❓Why This Project is Needed

Stock market data is sequential and highly volatile. Traditional machine learning models struggle to capture long-term dependencies in such data.

This project solves that by:

* Using LSTM to model time-based dependencies
* Providing a user-friendly interface for predictions
* Making complex ML concepts accessible through visualization
* Allowing users to analyze trends, not just predictions

---

## ⚙️ How It Works (Implementation)

### 1️⃣ Data Processing

* User uploads a CSV dataset
* Relevant columns (Close Price, Volume) are selected
* Data is normalized (0–1 range) for better training


### 2️⃣ Sequence Creation (Sliding Window)

* Data is divided into sequences (e.g., 50 time steps)
* Each sequence is used to predict the next value
* Converts time series into supervised learning format


### 3️⃣ Model Architecture

* LSTM Layer → Captures temporal dependencies
* Dropout Layer → Prevents overfitting
* Dense Layer → Produces final prediction

### 4️⃣ Model Training

* Model learns from historical data
* Loss Function: Mean Squared Error (MSE)
* Optimizer: Adam

### 5️⃣ Model Optimization

* Model weights are saved after training
* On future runs, model loads instantly (no retraining)
* Improves performance and efficiency

### 6️⃣ Prediction

* Latest sequence is passed to model
* Predicts next closing price
* Output is converted back to real value (denormalization)

### 7️⃣ Visualization & Insights

* 📈 Close Price Trend (graph)
* 📊 Volume Trend (graph)
* 📉 Trend Detection (upward/downward)
* 📊 Volume Analysis (high/low activity)
* 📊 Key Metrics (last price, predicted price, difference)

## 🔥 Features

* 🔐 Login-based dashboard (demo authentication)
* 📂 Upload custom stock dataset
* 🤖 LSTM-based prediction
* 📊 Interactive visualizations
* 📉 Automatic trend analysis
* ⚡ Model saving & loading
* 🎛️ Adjustable parameters (epochs, sequence length)



## 🧠 Technologies Used

* Python
* TensorFlow / Keras
* Pandas & NumPy
* Matplotlib
* Streamlit


## 📂 Project Structure

StockSense-LSTM/
│
├── Core/
│   ├── data_loader.py
│   └── model.py
│
├── Dashboard/
│   └── app.py
│
├── Data/
│   └── stock_data.csv
│
├── models/
│   └── lstm_model.weights.h5
│
├── config.json
├── main.py
├── requirements.txt
└── README.md
```


## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```
git clone https://github.com/Vaishnavi-salunke/StockSense-LSTM.git
cd StockSense-LSTM
```



### 2️⃣ Create Virtual Environment

```
python -m venv venv
venv\Scripts\activate
```

---

### 3️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

### 4️⃣ Run Dashboard

```
streamlit run Dashboard/app.py
```

---

## 🔐 Login Credentials

```
Username: admin  
Password: 1234
```

---

## 📊 Output

* Predicted stock price
* Price trend visualization
* Volume trend visualization
* Trend insights
* Volume insights
* Performance metrics

---

## 🧠 Key Concepts Used

* Time Series Forecasting
* LSTM (Deep Learning)
* Sliding Window Technique
* Data Normalization
* Model Persistence

---

## ⚠️ Limitations

* Trained on limited dataset
* Predictions may vary across stocks
* Login system is for demonstration only

---

## 🚀 Future Improvements

* Multi-stock support
* Real-time stock API integration
* Buy/Sell recommendations
* Advanced UI design
* Cloud deployment


