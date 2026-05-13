import os, random, yaml
import numpy as np
import pandas as pd
import torch
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    tf.random.set_seed(seed)
    
    
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
    
    
def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
    
    
def load_parquet(path):
    return pd.read_parquet(path, engine="pyarrow")


def save_parquet(df, path):
    df.to_parquet(path, engine = "pyarrow")
    
    
def count_id(df, user_col = "user_id", item_col = "parent_asin"):
    n_users = df[user_col].nunique()
    n_items = df[item_col].nunique()
    return n_users, n_items


def get_early_stopping(cfg):
    return tf.keras.callbacks.EarlyStopping(
        monitor = cfg["monitor"],
        patience = cfg["patience"],
        min_delta = cfg["min_delta"],
        restore_best_weights = True,
    )
    
    
def get_metrics(preds, trues):
    mse = mean_squared_error(trues, preds)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(trues, preds)
    mape = mean_absolute_percentage_error(trues, preds) * 100
    return rmse, mae, mse, mape