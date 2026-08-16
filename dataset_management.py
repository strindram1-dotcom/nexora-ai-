import os
import streamlit as st
import pandas as pd

from config import DATA_DIR
from core.data_manager import TabularDataset, ImageDataset, load_csv, load_excel

st.set_page_config(page_title="Dataset Management", page_icon="📊", layout="wide")
st.title("📊 Dataset Management")

kind = st.radio("Dataset type", ["Tabular (CSV / Excel)", "Image folder (zip)"], horizontal=True)

# ============================================================ TABULAR
if kind.startswith("Tabular"):
    file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx", "xls"])
    if file is not None:
        df = load_csv(file) if file.name.endswith(".csv") else load_excel(file)
        ds = TabularDataset(df)
        st.session_state.dataset = ds
        st.session_state.dataset_kind = "tabular"
        st.session_state.dataset_name = file.name

    if st.session_state.dataset_kind == "tabular" and st.session_state.dataset is not None:
        ds: TabularDataset = st.session_state.dataset

        st.subheader("Preview")
        st.dataframe(ds.df.head(20), use_container_width=True)

        summ = ds.summary()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", summ["n_rows"])
        c2.metric("Columns", summ["n_cols"])
        c3.metric("Duplicate rows", summ["n_duplicates"])
        c4.metric("Columns w/ missing", sum(1 for v in summ["missing"].values() if v > 0))

        with st.expander("Column details"):
            info_df = pd.DataFrame({
                "dtype": summ["dtypes"],
                "missing": summ["missing"],
            })
            st.dataframe(info_df, use_container_width=True)

        st.subheader("Cleaning")
        c1, c2 = st.columns(2)
        with c1:
            missing_strategy = st.selectbox("Missing value strategy", ["mean", "median", "mode", "drop"])
            if st.button("Apply missing-value handling"):
                ds.handle_missing(missing_strategy)
                st.success("Missing values handled.")
        with c2:
            if st.button("Drop duplicate rows"):
                before = len(ds.df)
                ds.drop_duplicates()
                st.success(f"Dropped {before - len(ds.df)} duplicate rows.")

        if st.button("Encode categorical feature columns (label encoding)"):
            ds.encode_categoricals()
            st.success("Categorical columns encoded.")

        st.subheader("Target Selection")
        target_col = st.selectbox("Target / label column", ds.df.columns.tolist())
        task_hint = st.selectbox("Task type", ["Auto-detect", "classification", "regression"])
        if st.button("Set target & prepare arrays", type="primary"):
            task_type = None if task_hint == "Auto-detect" else task_hint
            detected = ds.set_target(target_col, task_type)
            scale = st.session_state.get("scale_method", "standard")
            X, y = ds.get_arrays(scale="standard")
            X_train, X_val, y_train, y_val = ds.split(X, y, test_size=0.2, random_state=42)

            st.session_state.X_train, st.session_state.X_val = X_train, X_val
            st.session_state.y_train, st.session_state.y_val = y_train, y_val
            st.session_state.dataset = ds

            st.success(f"Target set to **{target_col}** — detected task: **{detected}**. "
                       f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")

        if st.session_state.X_train is not None:
            st.info(f"✅ Ready for modeling — task: **{ds.task_type}**, "
                    f"features: **{len(ds.feature_columns)}**, "
                    f"classes: **{ds.class_names if ds.task_type == 'classification' else 'N/A'}**")

# ============================================================ IMAGE
else:
    st.markdown("Upload a **.zip** file containing one sub-folder per class, e.g. `cats/`, `dogs/`.")
    zfile = st.file_uploader("Upload image dataset (zip)", type=["zip"])
    c1, c2, c3 = st.columns(3)
    img_size = c1.number_input("Image size (square)", min_value=16, max_value=256, value=64, step=8)
    grayscale = c2.checkbox("Grayscale", value=False)
    max_per_class = c3.number_input("Max images per class (0 = all)", min_value=0, value=200, step=50)

    if zfile is not None and st.button("Extract & Load", type="primary"):
        zpath = os.path.join(DATA_DIR, zfile.name)
        with open(zpath, "wb") as f:
            f.write(zfile.getbuffer())
        extract_dir = os.path.join(DATA_DIR, "extracted_" + os.path.splitext(zfile.name)[0])
        os.makedirs(extract_dir, exist_ok=True)
        root = ImageDataset.extract_zip(zpath, extract_dir)

        img_ds = ImageDataset(root, image_size=(img_size, img_size), grayscale=grayscale)
        with st.spinner("Decoding images with OpenCV..."):
            X, y = img_ds.load(max_per_class=max_per_class or None)

        X_train, X_val, y_train, y_val = img_ds.split(test_size=0.2, random_state=42)

        st.session_state.dataset = img_ds
        st.session_state.dataset_kind = "image"
        st.session_state.dataset_name = zfile.name
        st.session_state.X_train, st.session_state.X_val = X_train, X_val
        st.session_state.y_train, st.session_state.y_val = y_train, y_val

        st.success(f"Loaded {len(X)} images across {len(img_ds.class_names)} classes: {img_ds.class_names}")
        st.write(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}")

    if st.session_state.dataset_kind == "image" and st.session_state.dataset is not None:
        img_ds: ImageDataset = st.session_state.dataset
        st.subheader("Sample images")
        cols = st.columns(6)
        for i in range(min(6, len(img_ds.X))):
            img = img_ds.X[i]
            disp = img.transpose(1, 2, 0) if img.shape[0] in (1, 3) else img
            cols[i].image(disp, caption=img_ds.class_names[img_ds.y[i]], use_container_width=True)