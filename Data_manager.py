"""
NEXORA AI - Data Manager
Handles dataset ingestion (tabular CSV/XLSX and image folders/zip),
cleaning, encoding, scaling and train/test splitting.
"""
import os
import io
import zipfile
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder


class TabularDataset:
    """Wraps a pandas DataFrame and provides preprocessing utilities."""

    def __init__(self, df: pd.DataFrame):
        self.raw_df = df.copy()
        self.df = df.copy()
        self.target_column = None
        self.feature_columns = []
        self.label_encoder = None
        self.scaler = None
        self.task_type = None  # "classification" or "regression"
        self.class_names = None

    # ---------- Inspection ----------
    def summary(self) -> dict:
        df = self.df
        return {
            "n_rows": len(df),
            "n_cols": df.shape[1],
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing": df.isnull().sum().to_dict(),
            "n_duplicates": int(df.duplicated().sum()),
        }

    # ---------- Cleaning ----------
    def handle_missing(self, strategy: str = "mean"):
        """strategy: mean | median | mode | drop"""
        df = self.df
        if strategy == "drop":
            self.df = df.dropna()
            return self.df
        for col in df.columns:
            if df[col].isnull().sum() == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                if strategy == "mean":
                    df[col] = df[col].fillna(df[col].mean())
                elif strategy == "median":
                    df[col] = df[col].fillna(df[col].median())
                else:
                    df[col] = df[col].fillna(df[col].mode().iloc[0])
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "unknown")
        self.df = df
        return self.df

    def drop_duplicates(self):
        self.df = self.df.drop_duplicates()
        return self.df

    def encode_categoricals(self, columns=None):
        """Label-encodes categorical feature columns (not the target)."""
        df = self.df
        columns = columns or [c for c in df.columns if df[c].dtype == "object" and c != self.target_column]
        encoders = {}
        for col in columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        self.df = df
        self.cat_encoders = encoders
        return self.df

    def set_target(self, target_column: str, task_type: str = None):
        self.target_column = target_column
        self.feature_columns = [c for c in self.df.columns if c != target_column]
        if task_type is None:
            n_unique = self.df[target_column].nunique()
            is_numeric = pd.api.types.is_numeric_dtype(self.df[target_column])
            task_type = "regression" if (is_numeric and n_unique > 20) else "classification"
        self.task_type = task_type
        return self.task_type

    def get_arrays(self, scale: str = "standard"):
        """Returns X, y ready for training. Encodes target if classification."""
        df = self.df
        X = df[self.feature_columns].values.astype(np.float32)
        y_raw = df[self.target_column].values

        if self.task_type == "classification":
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y_raw).astype(np.int64)
            self.class_names = list(self.label_encoder.classes_.astype(str))
        else:
            y = y_raw.astype(np.float32)

        if scale == "standard":
            self.scaler = StandardScaler()
            X = self.scaler.fit_transform(X)
        elif scale == "minmax":
            self.scaler = MinMaxScaler()
            X = self.scaler.fit_transform(X)

        return X.astype(np.float32), y

    def split(self, X, y, test_size=0.2, random_state=42, stratify_classification=True):
        stratify = y if (self.task_type == "classification" and stratify_classification) else None
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


class ImageDataset:
    """Loads an image classification dataset from a folder-of-folders structure
    (class_name/*.png) or a zip file containing such a structure, using OpenCV
    for decoding and resizing."""

    def __init__(self, root_dir: str, image_size=(64, 64), grayscale=False):
        self.root_dir = root_dir
        self.image_size = image_size
        self.grayscale = grayscale
        self.class_names = []
        self.X = None
        self.y = None

    @staticmethod
    def extract_zip(zip_path: str, extract_to: str) -> str:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_to)
        # If the zip contains a single top-level folder, descend into it
        entries = [e for e in os.listdir(extract_to) if not e.startswith("__MACOSX")]
        if len(entries) == 1 and os.path.isdir(os.path.join(extract_to, entries[0])):
            return os.path.join(extract_to, entries[0])
        return extract_to

    def load(self, max_per_class=None):
        classes = sorted([d for d in os.listdir(self.root_dir)
                           if os.path.isdir(os.path.join(self.root_dir, d))])
        self.class_names = classes
        X, y = [], []
        for idx, cls in enumerate(classes):
            cls_dir = os.path.join(self.root_dir, cls)
            files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
            if max_per_class:
                files = files[:max_per_class]
            for f in files:
                path = os.path.join(cls_dir, f)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE if self.grayscale else cv2.IMREAD_COLOR)
                if img is None:
                    continue
                img = cv2.resize(img, self.image_size)
                if not self.grayscale:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                X.append(img)
                y.append(idx)
        X = np.array(X, dtype=np.float32) / 255.0
        if self.grayscale:
            X = np.expand_dims(X, 1)  # N,1,H,W
        else:
            X = np.transpose(X, (0, 3, 1, 2))  # N,C,H,W
        y = np.array(y, dtype=np.int64)
        self.X, self.y = X, y
        return X, y

    def split(self, test_size=0.2, random_state=42):
        return train_test_split(self.X, self.y, test_size=test_size,
                                 random_state=random_state, stratify=self.y)


def load_csv(file_obj) -> pd.DataFrame:
    return pd.read_csv(file_obj)


def load_excel(file_obj) -> pd.DataFrame:
    return pd.read_excel(file_obj)