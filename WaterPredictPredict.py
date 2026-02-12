'''
Author: Mohan Yin
Date: 2025-12-10 09:12:24
LastEditTime: 2026-01-13 13:56:57
FilePath: \Flowpredict_update\WaterPredictPredict.py
Description: 
'''
# WaterPredictPredict.py
import torch
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from WaterPredictModel import stl_decompose, prepare_time_features, create_sequences_with_features, SeasonalLSTM

class DemandForecaster:
    def __init__(self, lstm_path, prophet_path, scaler_path, feature_scaler_path, seq_len=24):
        self.seq_len = seq_len
        self.lstm_model = SeasonalLSTM(input_size=8)
        self.lstm_model.load_state_dict(torch.load(lstm_path))
        self.lstm_model.eval()

        self.prophet = joblib.load(prophet_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_scaler = joblib.load(feature_scaler_path)

    def predict(self, df: pd.DataFrame):
        series = df['flow']
        time_features = prepare_time_features(df)
        trend, seasonal, resid = stl_decompose(series, period=24)
        trend_resid = (trend + resid).dropna()

        seasonal_scaled = self.scaler.transform(seasonal.values.reshape(-1, 1))
        features_scaled = self.feature_scaler.transform(time_features.loc[seasonal.index])

        X_test, _ = create_sequences_with_features(seasonal_scaled.flatten(), features_scaled, self.seq_len)
        with torch.no_grad():
            seasonal_pred_scaled = self.lstm_model(torch.tensor(X_test).float()).squeeze().numpy()

        seasonal_pred = self.scaler.inverse_transform(seasonal_pred_scaled.reshape(-1, 1)).flatten()
        trend_resid_pred = self.prophet.predict(pd.DataFrame({'ds': trend_resid.index}))['yhat'].values

        min_len = min(len(seasonal_pred), len(trend_resid_pred))
        final_pred = seasonal_pred[:min_len] + trend_resid_pred[:min_len]
        return final_pred

# 加载测试数据
df = pd.read_csv(r"xxx", parse_dates=['time'], index_col='time')

# 检查并移除时间索引中的无效值，防止chinese_calendar库报错
if df.index.isnull().any():
    print("Warning: time index contains NaT values. Dropping corresponding rows.")
    df = df[df.index.notna()]

def get_predictions(df_input):
    forecaster = DemandForecaster(
    lstm_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\lstm_202512.pth",
    prophet_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\prophet_model_202512.pkl",
    scaler_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\scaler_202512.pkl",
    feature_scaler_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\feature_scaler_202512.pkl",
    seq_len=24
    )  # 加载模型和scaler等
    return forecaster.predict(df_input)

# 初始化模型
forecaster = DemandForecaster(
    lstm_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\lstm_202512.pth",
    prophet_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\prophet_model_202512.pkl",
    scaler_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\scaler_202512.pkl",
    feature_scaler_path=r"D:\corner_work\model\Xinqu_Flowpredict\WaterPredict_checkpoints_xxx\feature_scaler_202512.pkl",
    seq_len=24
    )

# 获取预测结果
predictions = forecaster.predict(df)

# 可视化或保存
print(predictions)

# 获取真实值
true_values = df['flow'].values[-len(predictions):]

# 计算R2和MSE
r2 = r2_score(true_values, predictions)
mse = mean_squared_error(true_values, predictions)

print(f"R2 Score: {r2:.4f}")
print(f"MSE: {mse:.4f}")

# 可视化预测结果和真实值
plt.figure(figsize=(12, 6))
plt.plot(df.index[-len(predictions):], true_values, label='真实值')
plt.plot(df.index[-len(predictions):], predictions, label='预测值')
plt.title(f'预测结果 vs 真实值 (R2: {r2:.4f}, MSE: {mse:.4f})')
plt.xlabel('时间')
plt.ylabel('流量')
plt.legend()
plt.grid(True)
plt.show()
