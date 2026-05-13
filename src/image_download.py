import os, ast, requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
# DataFrame 안의 이미지 컬럼에서 실제 URL을 추출해 로컬 파일로 저장 후, 저장 경로를 컬럼에 추가

class ImageDownloader:
    def __init__(self, out_dir, max_workers, timeout):
        self.out_dir = out_dir 
        self.max_workers = max_workers
        self.timeout = timeout
        self.session = requests.Session()
        
    def _extract_first_url(self, img_data):
        if isinstance(img_data, str): 
            try:
                img_data = ast.literal_eval(img_data)
            except (ValueError, SyntaxError):
                return None
            
        if isinstance(img_data, list) and len(img_data) > 0:
            first = img_data[0] # 첫번째 이미지만 사용
            if isinstance(first, dict):
                return (first.get("medium_image_url")
                    or first.get("thumb")) 
            elif isinstance(first, str):
                return first
        return None


    def _download_one(self, args):
        if args is None:
            return None
        url, save_path = args
        if os.path.exists(save_path): 
            return save_path
        for _ in range(3): 
            try:
                response = self.session.get(url, timeout=self.timeout)
                if response.status_code == 200:
                    with open(save_path, "wb") as f:
                        f.write(response.content)
                    return save_path
            except Exception:
                continue
        return None
    
    
    def run(self, df, url_col, path_col, prefix, user_col=None, item_col=None, dedup_col=None):
        if dedup_col is not None:
            unique_df = df.drop_duplicates(dedup_col)
            urls = unique_df[url_col].apply(self._extract_first_url) 
            
            tasks = []
            for idx, row in unique_df.iterrows():
                url = urls[idx] 
                if url is None:
                    tasks.append(None)
                    continue
                fname = f"{prefix}_{idx}_{row[dedup_col]}.jpg"
                save_path = os.path.join(self.out_dir, fname)
                tasks.append((url, save_path))
                
            download_tasks = [t for t in tasks if t is not None] 
            print(f" {prefix} 이미지 다운로드 ({len(download_tasks)}개)")
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = [executor.submit(self._download_one, t) for t in download_tasks]
                pbar = tqdm(total=len(download_tasks))
                for f in as_completed(futures):
                    f.result()
                    pbar.update(1)
                pbar.close()

            path_map = {} 
            for (idx, row), task in zip(unique_df.iterrows(), tasks):
                key = row[dedup_col]
                if task is None:
                    path_map[key] = None
                else:
                    path_map[key] = task[1] if os.path.exists(task[1]) else None
            df[path_col] = df[dedup_col].map(path_map)  
        
        else: 
            urls = df[url_col].apply(self._extract_first_url)
            
            tasks = []
            for idx, row in df.iterrows():
                url = urls[idx]
                if url is None:
                    tasks.append(None)
                    continue
                fname = f"{prefix}_{idx}_{row[user_col]}_{row[item_col]}.jpg"
                save_path = os.path.join(self.out_dir, fname)# 명시적으로 첫번째만 1,2...  자동으로 반영
                tasks.append((url, save_path))
            
            download_tasks = [t for t in tasks if t is not None]
            print("리뷰 이미지 다운로드")
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = [executor.submit(self._download_one, t) for t in download_tasks]
                pbar = tqdm(total=len(download_tasks))
                for f in as_completed(futures):
                    f.result()
                    pbar.update(1)
                pbar.close()
            paths = []
            for task in tasks:
                if task is None:
                    paths.append(None)
                else:
                    paths.append(task[1] if os.path.exists(task[1]) else None)
            
            df[path_col] = paths 
        
        return df
