import requests
import json
from datetime import datetime, timedelta
import time

API_URL = "http://localhost:31001/FlowPredict"

def send_data_and_predict(outlet_type="high_zone", start_flow=100.0, predict_steps=8):
    print(f"开始测试出口类型: {outlet_type}")
    
    # 假设从当前时间的前24小时开始发送数据
    start_time = datetime.now() - timedelta(hours=24)
    
    for i in range(24):
        timestamp = start_time + timedelta(hours=i)
        flow_value = start_flow + i * 0.5 + (i % 5 - 2) * 2 # 模拟一些波动
        
        data = {
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "flow": flow_value,
            "outlet_type": outlet_type
        }
        
        headers = {"Content-Type": "application/json"}
        
        try:
            response = requests.post(API_URL, data=json.dumps(data), headers=headers)
            response_json = response.json()
            
            print(f"发送数据: {data['timestamp']}, {data['flow']:.2f} -> 状态码: {response.status_code}, 响应: {response_json}")
            
            if response.status_code == 200:
                print(f"预测结果: {response_json.get('predictions')}")
            
        except requests.exceptions.ConnectionError:
            print("错误: 无法连接到API。请确保Flask应用正在运行。")
            return
        except Exception as e:
            print(f"发送请求时发生错误: {e}")
            
        time.sleep(0.1) # 稍微延迟一下，模拟实时数据

    print(f"出口类型 {outlet_type} 测试完成。")

if __name__ == "__main__":
    # 你可以测试不同的出口类型
    send_data_and_predict(outlet_type="high_zone")
    # send_data_and_predict(outlet_type="low_zone", start_flow=50.0)
