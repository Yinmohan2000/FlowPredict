'''
Author: Mohan Yin
Date: 2025-12-10 09:12:24
LastEditTime: 2026-01-13 13:57:03
FilePath: \Flowpredict_update\WaterPredictTrain.py
Description: 
'''
# WaterPredictTrain.py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from prophet import Prophet
import joblib
import matplotlib.pyplot as plt
from WaterPredictModel import stl_decompose, prepare_time_features, create_sequences_with_features, SeasonalLSTM
import datetime

def train_prophet(series):
    df = pd.DataFrame({'ds': series.index, 'y': series.values})
    holidays = pd.DataFrame({
        'holiday': ['chuxi', 'qingming', 'wuyi', 'guoqing'],
        'ds': pd.to_datetime(['2025-01-29', '2025-04-04', '2025-05-01', '2025-10-01']),
        'lower_window': -1,
        'upper_window': 4
    })
    model = Prophet(holidays=holidays)
    model.fit(df)
    return model


def train_lstm_model(model, X_train, y_train, epochs=200):
    train_ds = TensorDataset(torch.tensor(X_train).float(), torch.tensor(y_train).float())
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_list = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in train_loader:
            pred = model(xb)
            loss = loss_fn(pred, yb.unsqueeze(1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        loss_list.append(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.6f}")

    # 画出损失曲线
    # plt.figure(figsize=(8, 4))
    # plt.plot(range(1, epochs + 1), loss_list, marker='o')
    # plt.title("LSTM 训练损失变化")
    # plt.xlabel("Epoch")
    # plt.ylabel("MSE Loss")
    # plt.grid(True)
    # plt.tight_layout()
    # plt.savefig("lstm_training_loss.png")
    # plt.close()

def train_pipeline(train_csv: str, save_dir: str = '.', seq_len: int = 24, epochs: int = 200):
    
    df = pd.read_csv(train_csv, parse_dates=['time'], index_col='time')
    # print(df.head(30))
    series = df['flow']
    time_features = prepare_time_features(df)
    trend, seasonal, resid = stl_decompose(series, period=24)
    trend_resid = (trend + resid).dropna()

    # 归一化
    scaler = MinMaxScaler(feature_range=(-1, 1))
    seasonal_scaled = scaler.fit_transform(seasonal.values.reshape(-1, 1))
    feature_scaler = MinMaxScaler(feature_range=(-1, 1))
    features_scaled = feature_scaler.fit_transform(time_features.loc[seasonal.index])
    # print("=== 数据检查 ===")
    # print("trend:", len(trend))
    # print("seasonal:", len(seasonal))
    # print("resid:", len(resid))
    # print("trend_resid:", len(trend_resid))
    # print("seasonal_scaled:", len(seasonal_scaled))
    # print("features_scaled:", features_scaled.shape)

    # 构造序列
    X_train, y_train = create_sequences_with_features(
        seasonal_scaled.flatten(),
        features_scaled,
        seq_len
    )

    # 训练 Prophet
    prophet_model = train_prophet(trend_resid)
    current_month = datetime.datetime.now().strftime("%Y%m")
    joblib.dump(prophet_model, f"{save_dir}/prophet_model_{current_month}.pkl")

    # print("X_train shape:", np.shape(X_train))
    # print("y_train shape:", np.shape(y_train))

    # 训练 LSTM
    model = SeasonalLSTM(input_size=X_train.shape[2])
    train_lstm_model(model, X_train, y_train, epochs=epochs)
    torch.save(model.state_dict(), f"{save_dir}/lstm_{current_month}.pth")

    # 保存归一化器
    joblib.dump(scaler, f"{save_dir}/scaler_{current_month}.pkl")
    joblib.dump(feature_scaler, f"{save_dir}/feature_scaler_{current_month}.pkl")

    print("训练完成，模型和缩放器已保存到：", save_dir)

if __name__ == "__main__":
    train_pipeline(
        train_csv=r"...",  # 新的分钟级数据CSV
        save_dir=r"...",   # 模型输出目录
        seq_len=24,
        epochs=200
    )