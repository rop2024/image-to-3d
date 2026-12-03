from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
COLMAP_PATH = Path(
    r"D:\@Development\_2_area\_3_Data_AI\Machine_Learning\@resource - colmap\colmap-x64-windows-cuda\COLMAP.bat"
)
INPUT_DIR = DATA_DIR / "input" / "original"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "outputs"
