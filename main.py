import numpy as np
from tensorflow.keras.optimizers import Adam
import tensorflow as tf


from src.path import SRC_DIR
from src.utils import ( load_yaml,
                       set_seed,
                       get_device,
                       get_early_stopping,
                       get_metrics,
)
from src.data import DataProcessor
from model.vital_rec import build_model, train_model

if __name__ == "__main__":
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        tf.config.experimental.set_memory_growth(gpu, True)
    cfg = load_yaml(f"{SRC_DIR}/config.yaml")
    set_seed(cfg["seed"])
    device = get_device()

    processor = DataProcessor(cfg, device) 
    n_user, n_items, train_df, val_df, test_df = processor.run() 

    x_train, y_train = processor.prepare_inputs(train_df)
    x_val, y_val = processor.prepare_inputs(val_df)
    x_test, y_test = processor.prepare_inputs(test_df)

    model = build_model(n_user, n_items, cfg)
    model.compile(
        optimizer = Adam(learning_rate = cfg["training"]["learning_rate"]),
        loss = "mean_squared_error",
        metrics = ["mean_absolute_error"],
    )
    model.summary()

    early_stopping = get_early_stopping(cfg["early_stopping"])
    history = train_model(model, x_train, y_train, x_val, y_val, cfg, early_stopping)

    y_pred = model.predict(x_test, batch_size = cfg["training"]["batch_size"]).flatten()
    rmse, mae, mse, mape = get_metrics(y_pred, y_test)
    print(f" RMSE: {rmse:.4f} | MAE: {mae:.4f} | MSE: {mse:.4f} | MAPE: {mape:.2f}%")

