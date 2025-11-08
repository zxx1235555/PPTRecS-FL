import os
import pandas as pd
import torch
from torch.utils.data import TensorDataset

def load_user_data(file_path):
    df = pd.read_csv(file_path)
    df['日期时间'] = pd.to_datetime(df['日期时间'])
    df = df.sort_values(by='日期时间')

    lat = df['纬度'].values
    lon = df['经度'].values

    if len(lat) < 2:
        return None  # 不足以构造样本

    inputs = []
    targets = []

    for i in range(len(lat) - 1):
        inputs.append([lat[i], lon[i]])
        targets.append([lat[i + 1], lon[i + 1]])

    X = torch.tensor(inputs, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    return TensorDataset(X, y)

