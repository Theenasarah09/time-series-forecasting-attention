Multivariate Time Series Forecasting using LSTm+Attention
project overview:
This project implements an LSTM Neural Network with a Custom Attention Mechanism to perform multivariate time-series forecasting.
A synthetic dataset with three features is generated to simulate real-world signals, and performance is compared against a naive baseline model.

This project is ideal for:
Machine learning students
Deep learning practitioners
Anyone learning LSTM + Attention for forecasting

Tech Stack:
Python
TensorFlow / Keras
NumPy, Pandas
Matplotlib
Scikit-Learn

 TimeSeriesForecasting
│── data/ (optional)
│── README.md
│── project_report.pdf
│── lstm_attention_forecasting.py
│── requirements.txt
│── plots/
│     └── prediction_plot.png

Installation
Clone the repository:

git clone https://github.com/Theenasarah09/time-series-forecasting-attention.git
cd your-repo

Install dependencies:
pip install -r requirements.txt

Running the Project
python lstm_attention_forecasting.py

Dataset Description
The dataset is synthetically generated using:
Sine wave
Cosine wave
Shifted sinusoid
Noise signal
Used to simulate real-world multivariate behaviour.

Model Architecture
LSTM (64 units, return sequences = True)
Custom Attention Layer
Dense layer (ReLU)
Output layer (1 neuron)

Evaluation Metrics
RMSE (Root Mean Squared Error)
MAE (Mean Absolute Error)
Baseline Naive Forecast RMSE

Results
Model	RMSE	MAE
LSTM + Attention	Low	Low
Naive Baseline	Higher	
The LSTM + Attention significantly outperforms the naive baseline.

Visualization
Actual vs Predicted plot:
plt.plot(y_test_inv, label="Actual")
plt.plot(pred_test_inv, label="LSTM+Attention")
(Include plot image if available)

Project PDF Report
A detailed PDF report is included:
📄 project_report.pdf

Contributing
Pull requests are welcome. For major changes, open an issue first to discuss.

Show Your Support
If you like this project, please give a ⭐ on GitHub to support!


