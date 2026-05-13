from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
IMAGE_DIR = PROJECT_ROOT / "data" / "images"
SRC_DIR = PROJECT_ROOT / "src"

def create_directories():
    for directory in [RAW_DATA_DIR ,PROCESSED_DIR,IMAGE_DIR]:
        directory.mkdir(parents = True, exist_ok = True)
        
create_directories()
