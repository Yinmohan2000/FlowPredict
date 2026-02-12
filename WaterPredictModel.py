'''
Author: Mohan Yin
Date: 2025-12-10 09:12:24
LastEditTime: 2026-01-13 13:56:48
FilePath: \Flowpredict_update\WaterPredictModel.py
Description: 
'''
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from chinese_calendar import is_workday, is_holiday

class DepthSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, padding='same', groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.norm = nn.BatchNorm1d(out_channels)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return self.activation(self.norm(x))

class SeasonalLSTM(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_layers=2):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            DepthSeparableConv(input_size, 64),
            DepthSeparableConv(64, 64)
        )
        self.lstm = nn.LSTM(64, hidden_size, num_layers, batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.feature_extractor(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def stl_decompose(series, period=24):
    stl = STL(series, period=period)
    result = stl.fit()
    return result.trend, result.seasonal, result.resid

def prepare_time_features(df):
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = df["dayofweek"].apply(lambda x: 1 if x >= 5 else 0)
    df["is_workday"] = df.index.map(lambda x: int(is_workday(x)))
    df["is_holiday"] = df.index.map(lambda x: int(is_holiday(x)))
    df["is_peak_hour"] = df["hour"].apply(lambda h: 1 if (6 <= h <= 9 or 17 <= h <= 20) else 0)
    return df[["hour", "dayofweek", "month", "is_weekend", "is_workday", "is_holiday", "is_peak_hour"]]

def create_sequences_with_features(series, features, seq_len=24):
    X, Y = [], []
    for i in range(len(series) - seq_len):
        seq_data = series[i:i + seq_len]
        seq_features = features[i:i + seq_len]
        combined = np.column_stack((seq_data.reshape(-1, 1), seq_features))
        X.append(combined)
        Y.append(series[i + seq_len])
    return np.array(X), np.array(Y)
