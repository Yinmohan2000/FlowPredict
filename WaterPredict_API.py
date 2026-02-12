'''
Author: Mohan Yin
Date: 2025-12-10 09:12:24
LastEditTime: 2026-01-13 13:52:33
FilePath: \Flowpredict_update\WaterPredict_API.py
Description: 
'''
import sys
target_path="./"
sys.path.append(target_path)
from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import torch
import os
import joblib
from datetime import datetime
from collections import deque # 导入deque
from WaterPredictModel import stl_decompose, prepare_time_features, create_sequences_with_features, SeasonalLSTM

app = Flask(__name__)

# 全局数据缓冲区，存储最新的24小时数据，按出口类型划分
data_buffers = {}

CHECKPOINTS_BASE_DIR = "./WaterPredict_checkpoints"
CONSOLIDATED_HISTORICAL_DATA_BASE_DIR = "./data"

# 全局预测器实例缓存，按出口类型划分
forecasters = {}

def get_latest_model_paths(outlet_type, checkpoints_base_dir=CHECKPOINTS_BASE_DIR):
    checkpoints_dir = os.path.join(checkpoints_base_dir, outlet_type)
    if not os.path.exists(checkpoints_dir):
        raise FileNotFoundError(f"Checkpoints directory not found for outlet type {outlet_type}: {checkpoints_dir}")

    latest_month = None
    
    # 查找最新的月份
    for filename in os.listdir(checkpoints_dir):
        if filename.startswith("prophet_model_") and filename.endswith(".pkl"):
            try:
                # 提取月份部分，例如 "202310"
                month_str = filename.split("_")[-1].split(".")[0]
                current_file_month = datetime.strptime(month_str, "%Y%m")
                if latest_month is None or current_file_month > latest_month:
                    latest_month = current_file_month
            except ValueError:
                continue # 忽略不符合命名规范的文件

    if latest_month is None:
        raise FileNotFoundError(f"No prophet model found for outlet type {outlet_type} in {checkpoints_dir}")

    latest_month_str = latest_month.strftime("%Y%m")
    
    # 构造最新模型的完整路径
    lstm_path = os.path.join(checkpoints_dir, f"lstm_{latest_month_str}.pth")
    prophet_path = os.path.join(checkpoints_dir, f"prophet_model_{latest_month_str}.pkl")
    scaler_path = os.path.join(checkpoints_dir, f"scaler_{latest_month_str}.pkl")
    feature_scaler_path = os.path.join(checkpoints_dir, f"feature_scaler_{latest_month_str}.pkl")

    # 检查所有文件是否存在
    if not all(os.path.exists(p) for p in [lstm_path, prophet_path, scaler_path, feature_scaler_path]):
        raise FileNotFoundError(f"Missing one or more model files for month {latest_month_str} and outlet type {outlet_type} in {checkpoints_dir}")

    return lstm_path, prophet_path, scaler_path, feature_scaler_path

class DemandForecaster:
    def __init__(self, outlet_type, seq_len=24):
        self.seq_len = seq_len
        self.outlet_type = outlet_type
        
        # 动态加载最新模型
        lstm_path, prophet_path, scaler_path, feature_scaler_path = get_latest_model_paths(outlet_type)

        self.lstm_model = SeasonalLSTM(input_size=8) # 修正input_size为8
        self.lstm_model.load_state_dict(torch.load(lstm_path))
        self.lstm_model.eval()

        self.prophet = joblib.load(prophet_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_scaler = joblib.load(feature_scaler_path)

    def predict(self, input_df: pd.DataFrame, predict_steps=8):
        # input_df 应该包含最新的24小时数据
        if len(input_df) < self.seq_len:
            raise ValueError(f"Input DataFrame must contain at least {self.seq_len} hours of data.")
        
        # 确保input_df的时间索引是连续的
        # 由于是滚动预测，每次预测都是基于最新的24小时数据
        series = input_df['flow']
        
        # 根据出口类型构建历史数据文件路径
        historical_data_file = os.path.join(CONSOLIDATED_HISTORICAL_DATA_BASE_DIR, f"hourly_flow_{self.outlet_type}.csv")

        # 加载历史数据，用于STL分解
        historical_series = pd.Series()
        if os.path.exists(historical_data_file) and os.stat(historical_data_file).st_size > 0:
            df_historical = pd.read_csv(historical_data_file, parse_dates=['time'], index_col='time')
            historical_series = pd.concat([historical_series, df_historical['flow']])

        # 合并输入数据和历史数据，并取最新的168小时进行STL分解
        combined_series = pd.concat([historical_series, series]).sort_index()
        
        # 取最新的168小时或所有可用数据进行STL分解
        stl_input_series = combined_series.tail(168) # 确保是Series，并且只取flow列
        
        # 1. 预测趋势和残差 (使用Prophet)
        # 生成未来时间戳用于Prophet预测
        last_timestamp = input_df.index[-1]
        future_timestamps = pd.date_range(start=last_timestamp, periods=predict_steps + 1, freq='H')[1:]
        
        # Prophet 预测需要一个 DataFrame，包含 'ds' 列
        prophet_future_df = pd.DataFrame({'ds': future_timestamps})
        # Prophet 模型会基于它训练时的数据进行趋势预测，这里只是为了获取未来趋势
        prophet_forecast = self.prophet.predict(prophet_future_df)
        # 获取未来的趋势和残差部分（yhat），这里我们假设Prophet已经包含了趋势和一部分残差
        trend_resid_pred = prophet_forecast['yhat'].values

        # 2. 预测季节性 (使用LSTM)
        # 对更长历史数据进行STL分解
        seasonal = pd.Series()
        try:
            _, seasonal_long, _ = stl_decompose(stl_input_series, period=24) # 假设周期为24小时
            seasonal = seasonal_long[-self.seq_len:] # 取最后24小时对应的季节性成分
        except Exception as e:
            print(f"STL decomposition failed: {e}. Using last known seasonal pattern from input_df.")
            # 简单的回退策略：如果STL分解失败，使用当前输入数据的季节性模式
            _, seasonal_fallback, _ = stl_decompose(series, period=24)
            seasonal = seasonal_fallback

        # 准备LSTM的输入序列和特征
        # LSTM进行滚动预测，每次预测一个小时
        seasonal_input = seasonal.values.reshape(-1, 1)
        time_features_input_df = input_df.copy()
        time_features_input_df.index = pd.to_datetime(time_features_input_df.index) # 确保索引是datetime类型
        time_features_input = prepare_time_features(time_features_input_df).values
        
        # 对seasonal_input和time_features_input进行缩放
        seasonal_scaled = self.scaler.transform(seasonal_input[-self.seq_len:])
        features_scaled = self.feature_scaler.transform(time_features_input[-self.seq_len:])
        
        # 存储预测的季节性结果
        seasonal_pred_list = []
        current_lstm_input_series = seasonal_scaled.flatten().tolist() # 用于构建LSTM输入的季节性序列
        current_lstm_input_features = features_scaled.tolist() # 用于构建LSTM输入的时间特征序列

        for k in range(predict_steps):
            # 准备LSTM的输入
            # 结合季节性序列和时间特征序列
            # LSTM input_size=7, 所以需要 1 (seasonal_value) + 6 (time_features)
            # 这里的combined需要24个时间步长的数据
            lstm_input_data = np.array(current_lstm_input_series[-self.seq_len:]).reshape(-1, 1)
            lstm_input_features = np.array(current_lstm_input_features[-self.seq_len:])
            
            combined_lstm_input = np.column_stack((lstm_input_data, lstm_input_features))
            X_test_k = combined_lstm_input[np.newaxis, :, :]

            with torch.no_grad():
                seasonal_pred_scaled_k = self.lstm_model(torch.tensor(X_test_k).float()).squeeze().item()
            
            # 逆缩放季节性预测值
            seasonal_pred_k = self.scaler.inverse_transform(np.array(seasonal_pred_scaled_k).reshape(-1, 1)).item()
            seasonal_pred_list.append(seasonal_pred_k)
            
            # 更新 current_lstm_input_series 和 current_lstm_input_features 用于下一次预测
            current_lstm_input_series.append(seasonal_pred_scaled_k) # 将预测的季节性(缩放后)加入序列
            
            # 生成下一个时间步的时间特征
            next_timestamp = future_timestamps[k]
            next_feature_df = pd.DataFrame({'flow': [0]}, index=[next_timestamp]) # flow值不重要，只为生成时间特征
            next_feature_df.index = pd.to_datetime(next_feature_df.index)
            next_time_features = prepare_time_features(next_feature_df).values.flatten().tolist()
            current_lstm_input_features.append(next_time_features)
            

        # 3. 合并预测结果
        final_pred = np.array(seasonal_pred_list) + trend_resid_pred[:predict_steps]
        
        # 返回未来时间戳和预测值
        timestamps_output = future_timestamps.strftime('%Y-%m-%d %H:%M:%S').tolist()
        return timestamps_output, final_pred.tolist()

# 初始化预测器
# forecaster = DemandForecaster(seq_len=24)

@app.route('/FlowPredict', methods=['POST'])
def predict():
    # 接收单个小时的流量数据
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400
    
    timestamp_str = data.get('timestamp')
    flow_value = data.get('flow')

    if not timestamp_str or flow_value is None:
        return jsonify({'error': 'Missing timestamp or flow data'}), 400

    outlet_type = data.get('outlet_type')
    if not outlet_type:
        return jsonify({'error': 'Missing outlet_type in request data'}), 400

    try:
        # 将时间戳字符串转换为 datetime 对象
        # 假设时间戳格式为 'YYYY-MM-DD HH:MM:SS'
        timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
    except ValueError:
        return jsonify({'error': 'Invalid timestamp format. Expected YYYY-MM-DD HH:MM:SS'}), 400
    
    # 获取或初始化对应出口的预测器实例
    if outlet_type not in forecasters:
        try:
            forecasters[outlet_type] = DemandForecaster(outlet_type=outlet_type)
        except FileNotFoundError as e:
            return jsonify({'error': str(e)}), 500
        except Exception as e:
            return jsonify({'error': f"Error initializing forecaster for {outlet_type}: {str(e)}"}), 500
    
    # 获取或初始化对应出口的数据缓冲区
    if outlet_type not in data_buffers:
        data_buffers[outlet_type] = deque(maxlen=24)

    # 将新数据添加到缓冲区
    data_buffers[outlet_type].append({'time': timestamp, 'flow': float(flow_value)})

    # 将新数据持久化到对应的 CONSOLIDATED_HISTORICAL_DATA_FILE 文件
    new_data_df = pd.DataFrame([{'time': timestamp, 'flow': float(flow_value)}])
    
    historical_data_file = os.path.join(CONSOLIDATED_HISTORICAL_DATA_BASE_DIR, f"hourly_flow_{outlet_type}.csv")

    # 如果文件不存在，则创建文件并写入表头，否则追加数据
    if not os.path.exists(historical_data_file):
        new_data_df.to_csv(historical_data_file, mode='w', header=True, index=False)
    else:
        new_data_df.to_csv(historical_data_file, mode='a', header=False, index=False)

    # 检查缓冲区是否已满24小时数据
    if len(data_buffers[outlet_type]) < 24:
        return jsonify({
            'status': 'pending',
            'message': f'Need {24 - len(data_buffers[outlet_type])} more hours of data to make a prediction for {outlet_type}.'
        }), 202 # 202 Accepted, indicates that the request has been accepted for processing, but the processing has not been completed.
    
    # 如果缓冲区已满，则进行预测
    try:
        # 将deque转换为DataFrame
        df_predict = pd.DataFrame(list(data_buffers[outlet_type]))
        df_predict = df_predict.set_index('time')
        df_predict = df_predict.sort_index() # 确保时间序列是排序的
        
        # 执行预测
        timestamps, predictions = forecasters[outlet_type].predict(df_predict)
        
        # 构造JSON响应
        results = [
            {'timestamp': ts, 'pred_flow': float(flow)} 
            for ts, flow in zip(timestamps, predictions)
        ]
        
        return jsonify({
            'status': 'success',
            'predictions': results,
        }), 200
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=31001, debug=True)