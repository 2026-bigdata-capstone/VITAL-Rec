import numpy as np
import pandas as pd
import os
from sklearn.model_selection import train_test_split

from src.path import RAW_DATA_DIR, PROCESSED_DIR, IMAGE_DIR
from src.utils import load_parquet, save_parquet, count_id, get_device
from src.roberta import RobertaExtractor
from src.vit import ViTExtractor
from src.image_download import ImageDownloader


class DataProcessor:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        
        data_cfg = cfg["data"]
        self.review_gz = data_cfg['review_gz']
        self.meta_gz = data_cfg["meta_gz"]
        self.test_size = data_cfg["test_size"]
        self.val_size = data_cfg["val_size"]
        self.seed = cfg["seed"]
        
        
    def _load_gz(self): 
        review_path = f"{RAW_DATA_DIR}/{self.review_gz}"
        meta_path = f"{RAW_DATA_DIR}/{self.meta_gz}"
        for path in [review_path, meta_path]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"파일이 존재하지 않습니다.: {path}")
        review_df = pd.read_json(review_path, lines = True, compression = "gzip")
        meta_df = pd.read_json(meta_path, lines = True, compression = "gzip")
        
        return review_df, meta_df
    
    
    def _save_checkpoint(self, df, cache_path):
        save_parquet(df, cache_path)
    
    
    
    def _extract_features(self, df, cache_path): 
        roberta_cfg = self.cfg["roberta"]
        vit_cfg = self.cfg["vit"]
        image_cfg = self.cfg["image"]
        
        if "item_image_path" not in df.columns or "review_image_path" not in df.columns:
            print("이미지 다운로드")
            downloader = ImageDownloader(
                out_dir=str(IMAGE_DIR),
                max_workers=image_cfg["max_workers"],
                timeout=image_cfg["timeout"]
            )
            if "item_image_path" not in df.columns:
                df = downloader.run(df, "images_meta", "item_image_path", "item", dedup_col="parent_asin")
                self._save_checkpoint(df, cache_path)
            if "review_image_path" not in df.columns:
                df = downloader.run(df, "images", "review_image_path", "review", user_col="user_id", item_col="parent_asin")
                self._save_checkpoint(df, cache_path)
            del downloader
        
        if "review_roberta" not in df.columns or "item_roberta" not in df.columns:
            print("Roberta 임베딩 추출")
            roberta = RobertaExtractor(
                model_ckpt=roberta_cfg["model_ckpt"],
                batch_size=roberta_cfg["batch_size"],
                max_length=roberta_cfg["max_length"],
                device=self.device,
            )
            if "review_roberta" not in df.columns:
                df = roberta.run(df, "review", "review_roberta")
                self._save_checkpoint(df, cache_path)
            if "item_roberta" not in df.columns:
                df = roberta.run(df, "item_text", "item_roberta")
                self._save_checkpoint(df, cache_path)
            del roberta
        
        df = df.dropna(subset=["item_image_path", "review_image_path"])
        
        if "item_image_vit" not in df.columns or "review_image_vit" not in df.columns:
            print("ViT 임베딩 추출")
            vit = ViTExtractor(
                model_ckpt=vit_cfg["model_ckpt"],
                batch_size=vit_cfg["batch_size"],
                device=self.device,
            )
            if "item_image_vit" not in df.columns:
                df = vit.run(df, "item_image_path", "item_image_vit")
                self._save_checkpoint(df, cache_path)
            if "review_image_vit" not in df.columns:
                df = vit.run(df, "review_image_path", "review_image_vit")
                self._save_checkpoint(df, cache_path)
            del vit
        
        return df
    
    
    def split_data(self,df):
        train_val_df, test_df = train_test_split(
            df,
            test_size = self.test_size,
            random_state= self.seed,
        )
        train_df, val_df = train_test_split(
            train_val_df,
            test_size = self.val_size,
            random_state=self.seed,
        )
        return train_df, val_df, test_df
    
    
    def prepare_inputs(self, split_df): # dataframe -> keras 입력 형태로 변경하는 함수.
        x =[
            split_df["user_id"].to_numpy(dtype=np.int32),
            split_df["parent_asin"].to_numpy(dtype = np.int32),
            np.array(split_df["review_roberta"].tolist(), dtype=np.float32), # (N,768)
            np.array(split_df["review_image_vit"].tolist(), dtype=np.float32),
            np.array(split_df["item_roberta"].tolist(), dtype=np.float32),
            np.array(split_df["item_image_vit"].tolist(), dtype=np.float32),
        ]
        y = split_df["rating"].to_numpy(dtype = np.float32)
        return x, y
    
    
    def run(self):
        cache_path = f"{PROCESSED_DIR}/preprocessed_data.parquet"

        if os.path.exists(cache_path):
            df = load_parquet(cache_path)
        else:
            print("전처리 시작")
            review_df, meta_df = self._load_gz()
            
            df = review_df.merge(
                meta_df[["parent_asin", "item_text", "images"]].rename(
                    columns = {"images": "images_meta"}
                ),
                on = "parent_asin",
                how="inner"
            )

            self._save_checkpoint(df, cache_path)

        df = self._extract_features(df, cache_path)
        print("전처리 완료")
        
        n_users, n_items = count_id(df)
        train_df, val_df, test_df = self.split_data(df)
        
        print(f"Users: {n_users} | Items: {n_items}")
        print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

        return n_users, n_items, train_df, val_df, test_df
