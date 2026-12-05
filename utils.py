import pandas as pd
from pathlib import Path

DATASET_PATH = Path.cwd().parent / "dataset"

def create_labels_csv():
    img_paths = list(DATASET_PATH.glob("**/*.jpg"))
    labels = [img_path.parent.name for img_path in img_paths]
    df = pd.DataFrame({"image_path": img_paths, "label": labels})
    df.to_csv(DATASET_PATH / "labels.csv", index=False)