import gc
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer,AutoModel


class RobertaExtractor:
    def __init__(self, model_ckpt, batch_size, max_length, device):
        self.model_ckpt = model_ckpt
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        
        self.tokenizer, self.model = self._load_model()
        self.embedding_dim = self.model.config.hidden_size
        
        
    def _load_model(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_ckpt)
        model = AutoModel.from_pretrained(self.model_ckpt).eval().to(self.device)
        return tokenizer, model
    
    
    @torch.inference_mode()
    def _encode_batch(self, texts):
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        batch_emb = outputs.last_hidden_state[:, 0, :]

        result = batch_emb.cpu().numpy()
        del inputs, outputs, batch_emb
        return result


    def run(self, df, text_col, output_col):
        texts = df[text_col].astype(str).tolist()
        all_embeddings = []
        
        print(f"{output_col} 추출")
        for i in tqdm(range(0, len(texts), self.batch_size)):
            batch_texts = texts[i : i + self.batch_size]
            embs = self._encode_batch(batch_texts)
            all_embeddings.append(embs)
            
        df[output_col] = np.vstack(all_embeddings).tolist()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()

        return df
