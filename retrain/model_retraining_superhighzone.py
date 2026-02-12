import os
from datetime import datetime, timedelta
import pandas as pd
from ..WaterPredictTrain import train_pipeline
import shutil

LAST_TRAINING_DATE_FILE = "./train_time/superhigh_last_training_date.txt"
CONSOLIDATED_HISTORICAL_DATA_FILE = "./data/hourly_flow_superhigh_zone.csv"
MODEL_CHECKPOINTS_DIR = "./WaterPredict_checkpoints/superhigh_zone"

def get_last_training_date():
    """读取上次模型训练的日期"""
    if os.path.exists(LAST_TRAINING_DATE_FILE):
        with open(LAST_TRAINING_DATE_FILE, 'r') as f:
            date_str = f.read().strip()
            if date_str:
                return datetime.strptime(date_str, "%Y-%m-%d")
    return None

def update_last_training_date():
    """更新上次模型训练的日期为当前日期"""
    with open(LAST_TRAINING_DATE_FILE, 'w') as f:
        f.write(datetime.now().strftime("%Y-%m-%d"))

def should_retrain():
    """判断是否需要触发模型重训练（每月一次）"""
    last_train_date = get_last_training_date()
    current_date = datetime.now()

    if last_train_date is None:
        print("首次运行，触发模型初始训练。")
        return True

    # 判断是否已跨月
    if current_date.year > last_train_date.year or \
       (current_date.year == last_train_date.year and current_date.month > last_train_date.month):
        print(f"距离上次训练日期 {last_train_date.strftime('%Y-%m-%d')} 已超过一个月，触发模型重训练。")
        return True
    
    print(f"未达到重训练条件。上次训练日期: {last_train_date.strftime('%Y-%m-%d')}")
    return False

def run_retraining_process():
    """执行模型重训练的完整流程"""
    print("开始模型训练流程...")

    # 确保历史数据文件存在且不为空，否则无法训练
    if not os.path.exists(CONSOLIDATED_HISTORICAL_DATA_FILE) or os.stat(CONSOLIDATED_HISTORICAL_DATA_FILE).st_size == 0:
        print(f"历史数据文件 {CONSOLIDATED_HISTORICAL_DATA_FILE} 不存在或为空，跳过重训练。")
        return

    try:
        print(f"调用历史数据文件: {CONSOLIDATED_HISTORICAL_DATA_FILE}")
        
        # 调用 WaterPredictTrain.py 中的 train_pipeline 函数进行模型重训练
        train_pipeline(
            train_csv=CONSOLIDATED_HISTORICAL_DATA_FILE,
            existing_data_csv=CONSOLIDATED_HISTORICAL_DATA_FILE, # 此时它就是历史数据
            save_dir=MODEL_CHECKPOINTS_DIR,
            seq_len=60,
            epochs=200
        )
        print("模型重训练完成。")

        # === 新增：模型重训练后进行数据清理，去除最早的30天数据 ===
        print("开始历史数据清理流程（去除最早30天数据）...")
        df_all = pd.read_csv(CONSOLIDATED_HISTORICAL_DATA_FILE, parse_dates=['time']) # 再次添加编码
        
        if len(df_all) > 0:
            df_all = df_all.sort_values(by='time')
            # 计算要去除的最早30天数据的截止时间
            oldest_time = df_all['time'].min()
            cutoff_time_for_removal = oldest_time + pd.Timedelta(days=30)
            
            df_cleaned = df_all[df_all['time'] >= cutoff_time_for_removal]
            
            if len(df_cleaned) < len(df_all):
                df_cleaned.to_csv(CONSOLIDATED_HISTORICAL_DATA_FILE, index=False) # 保存时也使用编码
                print(f"[INFO] 历史数据清理完成，去除了 {len(df_all) - len(df_cleaned)} 条记录，保留了 {len(df_cleaned)} 条记录。")
            else:
                print("[INFO] 历史数据无需清理，所有记录都在最近30天内（相对于最早记录）。")
        else:
            print("[INFO] 历史数据为空，无需清理。")
        
        print("历史数据清理流程完成。")
        # === 结束新增数据清理逻辑 ===


        # 更新上次训练日期
        update_last_training_date()
        print("更新上次训练日期完成。")

        # 新增：重启 API 服务以加载新模型
        print("尝试重启 WaterPredict API 服务...")
        os.system("sudo systemctl restart waterpredict_api.service")
        print("重启 WaterPredict API 服务命令已发送。")

    except Exception as e:
        print(f"模型重训练失败: {e}")

if __name__ == "__main__":
    
    if should_retrain():
        run_retraining_process()
    else:
        print("不需要重训练。")
