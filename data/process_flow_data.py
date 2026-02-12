import pandas as pd
import numpy as np

def calculate_hourly_flow(input_file, output_file, time_column, flow_column):
    try:
        df = pd.read_excel(input_file)
    except FileNotFoundError:
        print(f"错误：文件 {input_file} 未找到。")
        return
    except Exception as e:
        print(f"读取文件时发生错误：{e}")
        return

    if flow_column not in df.columns or time_column not in df.columns:
        print(f"错误：文件 {input_file} 缺少必要的列（{flow_column} 或 {time_column}）。请检查列名。")
        return

    df[time_column] = pd.to_datetime(df[time_column], format='mixed')
    df = df.set_index(time_column)

    # 筛选出每小时的最后一分钟和第一分钟
    hourly_data = df.groupby(pd.Grouper(freq='h')).agg({
        flow_column: [
            ('start_of_hour_flow', 'first'),
            ('end_of_hour_flow', 'last')
        ]
    })

    hourly_data['flow'] = hourly_data[flow_column]['end_of_hour_flow'] - hourly_data[flow_column]['start_of_hour_flow']

    # 重置索引，将小时作为一列
    hourly_flow_df = hourly_data[['flow']].reset_index()
    hourly_flow_df.columns = ['time', 'flow']

    # 移除时区信息，以便写入Excel
    hourly_flow_df['time'] = hourly_flow_df['time'].dt.tz_localize(None)

    try:
        hourly_flow_df.to_excel(output_file, index=False)
        print(f"每小时流量数据已成功保存到 {output_file}")
    except Exception as e:
        print(f"保存文件时发生错误：{e}")

    return hourly_flow_df  # 添加这行：返回DataFrame


if __name__ == "__main__":
    # 处理 rowdata_limin.xlsx
    # input_excel_file_limin = "data/rowdata_limin.xlsx"
    # output_excel_file_limin = "data/hourly_flow_data_limin.xlsx"
    time_col = "time"
    flow_col = "out_flow_m3/h"
    # df_limin = calculate_hourly_flow(input_excel_file_limin, output_excel_file_limin, time_col, flow_col)  # 接收返回值
    #
    # # 处理 rowdata_songbei.xlsx
    # input_excel_file_songbei = "data/rowdata_songbei.xlsx"
    # output_excel_file_songbei = "data/hourly_flow_data_songbei.xlsx"
    # df_songbei = calculate_hourly_flow(input_excel_file_songbei, output_excel_file_songbei, time_col, flow_col)  # 接收返回值

    # 处理 rowdata_songbei.xlsx
    input_excel_file_limin2 = "data/rowdata_limin_2.xlsx"
    output_excel_file_limin2 = "data/hourly_flow_data_limin_2.xlsx"
    df_limin2 = calculate_hourly_flow(input_excel_file_limin2, output_excel_file_limin2, time_col, flow_col)  # 接收返回值

    # # 保存为CSV - 现在使用DataFrame对象
    # if df_limin is not None:
    #     df_limin.to_csv('data/hourly_flow_data_limin.csv', index=False, encoding='utf-8')
    #     print(f"每小时流量数据已保存为CSV: data/hourly_flow_data_limin.csv")
    #
    # if df_songbei is not None:
    #     df_songbei.to_csv('data/hourly_flow_data_songbei.csv', index=False, encoding='utf-8')
    #     print(f"每小时流量数据已保存为CSV: data/hourly_flow_data_songbei.csv")

    if df_limin2 is not None:
        df_limin2.to_csv('data/hourly_flow_data_limin_2.csv', index=False, encoding='utf-8')
        print(f"每小时流量数据已保存为CSV: data/hourly_flow_data_limin_2.csv")