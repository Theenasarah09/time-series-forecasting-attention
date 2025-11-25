#imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import layers, models
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

# For baseline ARIMA model
from statsmodels.tsa.arima.model import ARIMA

# 2. SYNTHETIC MULTIVARIATE DATA GENERATION
np.random.seed(42)

time = np.arange(0, 1500)
feature1 = np.sin(0.02*time)
feature2 = np.cos(0.015*time)
feature3 = np.sin(0.01*time + 1) * 0.5

noise = np.random.normal(0, 0.1, size=len(time))
target = feature1*0.6 + feature2*0.3 + feature3*0.2 + noise

df = pd.DataFrame({
    "f1_sin": feature1,
    "f2_cos": feature2,
    "f3_shift": feature3,
    "target": target
})

print(df.head())


# 3. TRAIN/TEST SPLIT

train_size = int(len(df) * 0.7)
val_size = int(len(df) * 0.2)

train = df[:train_size]
val = df[train_size:train_size+val_size]
test = df[train_size+val_size:]

# 4. SCALING

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train)
val_scaled = scaler.transform(val)
test_scaled = scaler.transform(test)

# 5. SEQUENCE GENERATOR FUNCTION

def create_sequences(data, lookback=30):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback, :3])  # 3 features
        y.append(data[i+lookback, 3])     # target column
    return np.array(X), np.array(y)

lookback = 30
X_train, y_train = create_sequences(train_scaled)
X_val, y_val = create_sequences(val_scaled)
X_test, y_test = create_sequences(test_scaled)


# 6. ATTENTION LAYER

class Attention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)
        self.dense_score = layers.Dense(1)

    def call(self, hidden_states):
        score = tf.nn.softmax(self.dense_score(hidden_states), axis=1)
        context = tf.reduce_sum(score * hidden_states, axis=1)
        return context


# 7. BUILD LSTM + ATTENTION MODEL

inputs = layers.Input(shape=(lookback, 3))
x = layers.LSTM(64, return_sequences=True)(inputs)
att = Attention()(x)
dense = layers.Dense(32, activation="relu")(att)
output = layers.Dense(1)(dense)

model = models.Model(inputs, output)
model.compile(optimizer='adam', loss='mse')

model.summary()


# 8. TRAINING

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=32
)


# 9. PREDICTION

pred_test = model.predict(X_test)

# Inverse scaling
def invert_scaling(pred, original_scaled):
    dummy = np.zeros((len(pred), 4))
    dummy[:,3] = pred[:,0]
    return scaler.inverse_transform(dummy)[:,3]

pred_test_inv = invert_scaling(pred_test, test_scaled)
y_test_inv = invert_scaling(y_test.reshape(-1,1), test_scaled)


# 10. PERFORMANCE METRICS

rmse = math.sqrt(mean_squared_error(y_test_inv, pred_test_inv))
mae = mean_absolute_error(y_test_inv, pred_test_inv)

print("LSTM+Attention RMSE:", rmse)
print("LSTM+Attention MAE:", mae)


# 11. BASELINE: NAIVE FORECAST

naive_pred = np.roll(y_test_inv, 1)
naive_pred[0] = y_test_inv[0]

naive_rmse = math.sqrt(mean_squared_error(y_test_inv, naive_pred))

print("Naive RMSE:", naive_rmse)


# 12. PLOT RESULTS
plt.figure(figsize=(12,5))
plt.plot(y_test_inv, label="Actual")
plt.plot(pred_test_inv, label="LSTM+Attention")
plt.legend()
plt.title("Actual vs Predicted")
plt.show()
