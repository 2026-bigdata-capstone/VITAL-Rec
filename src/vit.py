import gc
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from transformers import ViTImageProcessor, ViTModel


class ViTExtractor:
    def __init__(self, model_ckpt, batch_size, device):
        self.model_ckpt = model_ckpt
        self.batch_size = batch_size
        self.device = device
        
        self.processor, self.model = self._load_model()

    def _load_model(self):
        processor = ViTImageProcessor.from_pretrained(self.model_ckpt)
        model = ViTModel.from_pretrained(self.model_ckpt).eval().to(self.device)
        return processor, model
    
    
    @torch.inference_mode()
    def _encode_batch(self, images):
        inputs = self.processor(images = images, return_tensors = "pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        outputs = self.model(**inputs)
        batch_emb = outputs.last_hidden_state[:, 0, :]
        
        result = batch_emb.cpu().numpy()
        del inputs, outputs, batch_emb
        return result
    
    def run(self, df, path_col, output_col):
        paths = df[path_col].tolist()
        all_embeddings = []
        
        print(f"{output_col} 추출 ({len(paths)})")
        for i in tqdm(range(0, len(paths), self.batch_size)):
            batch_paths = paths[i : i + self.batch_size]
            batch_imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            embs = self._encode_batch(batch_imgs)
            all_embeddings.append(embs)
            
        df[output_col] = np.vstack(all_embeddings).tolist()
        
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()
        
        return df
