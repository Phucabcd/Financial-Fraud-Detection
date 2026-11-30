"""
Fraud Detection Demo - mo phong pipeline phat hien gian lan theo 7 buoc:
1. Nguon giao dich (rut tu tap test / tai CSV / nhap tay)
2. Kiem tra cau truc
3. Tien xu ly bang bo preprocess da luu (chi transform, khong fit lai)
4. Cham diem bang mo hinh XGBoost da luu
5. Quyet dinh theo nguong
6. Doi chieu nhan that (chi voi giao dich rut tu tap test)
7. Hien thi ket qua + nhat ky phien

Can dat cung thu muc voi app.py:
- fraud_preprocess.pkl  (bo tien xu ly da luu tren Drive)
- fraud_xgboost_full.pkl (mo hinh XGBoost da luu tren Drive)
- sample_test.csv        (mau giao dich tu tap test, co cot isFraud)
"""

import joblib
import pandas as pd
import streamlit as st

PREPROCESS_PATH = "fraud_preprocess.pkl"
MODEL_PATH = "fraud_xgboost_full.pkl"
SAMPLE_PATH = "sample_test.csv"

FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
NUMERIC = [c for c in FEATURES if c != "type"]
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

st.set_page_config(page_title="Fraud Detection Demo", layout="centered")
st.title("Phát hiện gian lận tài chính")
st.caption(
    "Mô hình XGBoost train trên PaySim (6,36 triệu giao dịch). "
    "Demo mô phỏng luồng giao dịch tự chảy qua pipeline, không nhập liệu hàng loạt bằng tay."
)


@st.cache_resource
def load_artifacts():
    preprocess = joblib.load(PREPROCESS_PATH)
    model = joblib.load(MODEL_PATH)
    return preprocess, model


@st.cache_data
def load_sample():
    return pd.read_csv(SAMPLE_PATH)


try:
    preprocess, model = load_artifacts()
except Exception:
    st.error(
        "Chưa tìm thấy file mô hình. Hãy đặt `fraud_preprocess.pkl` và "
        "`fraud_xgboost_full.pkl` (tải từ Drive) vào cùng thư mục với `app.py` rồi chạy lại."
    )
    st.stop()

if "log" not in st.session_state:
    st.session_state.log = []

threshold = st.sidebar.slider(
    "Ngưỡng gắn cờ (threshold)", min_value=0.05, max_value=0.95, value=0.5, step=0.05,
    help="Hạ ngưỡng: bắt được nhiều gian lận hơn nhưng báo động giả tăng. Tăng ngưỡng: ngược lại.",
)
st.sidebar.metric("Mô hình", "XGBoost (full data)")
st.sidebar.metric("F1 trên tập test", "0.9113")
st.sidebar.metric("ROC-AUC trên tập test", "0.9985")


def validate(df: pd.DataFrame):
    """Buoc 2: kiem tra cau truc. Tra ve (ok, danh sach van de)."""
    problems = []
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        problems.append(f"Thiếu cột: {', '.join(missing)}")
        return False, problems
    row = df.iloc[0]
    for col in NUMERIC:
        value = pd.to_numeric(row[col], errors="coerce")
        if pd.isna(value):
            problems.append(f"Cột {col} trống hoặc không phải số")
    if pd.isna(row["type"]) or str(row["type"]).strip() == "":
        problems.append("Cột type trống")
    return len(problems) == 0, problems

# def balance_check(df: pd.DataFrame):
#     """Buoc 2b: kiem tra so du hai phia.
#     Tra ve (lech phia gui, lech phia nhan).
#     Lech = so du thuc te - so du le ra phai co. Bang 0 nghia la khop.
#     Phia gui le ra:  newbalanceOrig  = oldbalanceOrg - amount
#     Phia nhan le ra: newbalanceDest  = oldbalanceDest + amount
#     """
#     row = df.iloc[0]
#     err_org = float(row["newbalanceOrig"]) - (float(row["oldbalanceOrg"]) - float(row["amount"]))
#     err_dest = float(row["newbalanceDest"]) - (float(row["oldbalanceDest"]) + float(row["amount"]))
#     return err_org, err_dest

def score(df: pd.DataFrame) -> float:
    """Buoc 3 + 4: tien xu ly bang preprocess da luu, cham xac suat gian lan."""
    X = df[FEATURES].copy()
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X_processed = preprocess.transform(X)
    return float(model.predict_proba(X_processed)[0, 1])


def verdict_text(pred: int, label):
    if label is None:
        return None
    if pred == 1 and label == 1:
        return "Bắt đúng gian lận"
    if pred == 0 and label == 1:
        return "Bỏ sót gian lận"
    if pred == 1 and label == 0:
        return "Báo động giả"
    return "Đúng, giao dịch hợp lệ"


def run_pipeline(df: pd.DataFrame, source: str, label=None):
    """Chay 1 giao dich qua cac buoc 2-7 va hien thi tung buoc."""
    st.markdown("#### Quy trình xử lý")

    st.markdown("✅ **Bước 1 · Nhận giao dịch**")
    display = df[FEATURES].copy()
    display["step"] = display["step"].astype(int)
    for col in MONEY:
        display[col] = display[col].map(lambda v: f"{v:,.0f} VNĐ".replace(",", "."))

    st.dataframe(display, use_container_width=True)

    ok, problems = validate(df)
    if not ok:
        st.markdown("⚠️ **Bước 2 · Kiểm tra cấu trúc: KHÔNG ĐẠT**")
        for p in problems:
            st.write(f"- {p}")
        st.warning(
            "Giao dịch không đủ điều kiện đưa vào mô hình, chuyển sang trạng thái "
            "**cần kiểm tra thủ công**. Trong hệ thống thật, dữ liệu thiếu bất thường "
            "tự nó đã là một tín hiệu rủi ro."
        )
        return
    st.markdown("✅ **Bước 2 · Kiểm tra cấu trúc:** đủ cột các tiêu chí, đúng kiểu dữ liệu")

    proba = score(df)
    st.markdown("✅ **Bước 3 · Tiền xử lý:** transform thành công")
    st.markdown(f"✅ **Bước 4 · Chấm điểm:** xác suất gian lận")
    st.progress(min(max(proba, 0.0), 1.0))

    pred = 1 if proba >= threshold else 0
    if pred == 1:
        st.markdown(
            f"🚩 **Bước 5 · Quyết định:** xác suất ≥ ngưỡng {threshold} → **GẮN CỜ GIAN LẬN**, "
            "chuyển kiểm tra thủ công trước khi cho qua"
        )
    else:
        st.markdown(
            f"✅ **Bước 5 · Quyết định:** xác suất < ngưỡng {threshold} → **cho qua**"
        )

    verdict = verdict_text(pred, label)
    if verdict is not None:
        st.markdown(f"🔍 **Bước 6 · Đối chiếu nhãn thật:** isFraud = {label} → **{verdict}**")

    
    st.session_state.log.append(
        {
            "Nguồn": source,
            "Loại": df.iloc[0]["type"],
            "Số tiền": float(df.iloc[0]["amount"]),
            "Xác suất gian lận": round(proba, 4),
            "Ngưỡng": threshold,
            "Dự đoán": "Gian lận" if pred == 1 else "Hợp lệ",
            "Nhãn thật": label,
            "Kết quả": verdict if verdict else "(không có nhãn)",
        }
    )


mode = st.radio(
    "Nguồn giao dịch",
    ["Rút ngẫu nhiên từ tập test", "Tải lên file CSV", "Nhập tay một giao dịch"],
    horizontal=True,
)

if mode == "Rút ngẫu nhiên từ tập test":
    try:
        sample = load_sample()
    except Exception:
        st.error(
            "Chưa có `sample_test.csv`. Hãy xuất file này từ Colab (xem hướng dẫn) "
            "và đặt cùng thư mục với `app.py`."
        )
        sample = None
    if sample is not None:
        st.caption(
            f"Đang có {len(sample)} giao dịch mẫu từ tập test "
            "(đã trộn thêm ca gian lận để dễ demo, tỉ lệ thật ngoài đời là 0,13%)."
        )
        if st.button("Rút 1 giao dịch và chạy qua pipeline"):
            row = sample.sample(1)
            label = int(row.iloc[0]["isFraud"]) if "isFraud" in row.columns else None
            run_pipeline(row.reset_index(drop=True), "Tập test", label)

elif mode == "Tải lên file CSV":
    uploaded = st.file_uploader(
        "File CSV cần có các cột: " + ", ".join(FEATURES) + " (thừa cột không sao)",
        type="csv",
    )
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error(f"File thiếu cột bắt buộc: {', '.join(missing)}. Không chấm được.")
        else:
            results = []
            for _, row in batch.iterrows():
                one = row.to_frame().T.reset_index(drop=True)
                ok, _ = validate(one)
                if not ok:
                    results.append({**{c: row[c] for c in FEATURES},
                                    "Xác suất gian lận": None,
                                    "Kết quả": "Cần kiểm tra thủ công (thiếu/sai dữ liệu)"})
                    continue
                proba = score(one)
                pred = 1 if proba >= threshold else 0
                label = int(row["isFraud"]) if "isFraud" in batch.columns and not pd.isna(row["isFraud"]) else None
                v = verdict_text(pred, label)
                results.append({**{c: row[c] for c in FEATURES},
                                "Xác suất gian lận": round(proba, 4),
                                "Kết quả": ("GẮN CỜ" if pred == 1 else "Cho qua") + (f" · {v}" if v else "")})
            out = pd.DataFrame(results)
            st.dataframe(out, use_container_width=True)
            flagged = (out["Kết quả"].str.contains("GẮN CỜ")).sum()
            manual = (out["Kết quả"].str.contains("thủ công")).sum()
            st.info(f"Tổng {len(out)} giao dịch · Gắn cờ: {flagged} · Cần kiểm tra thủ công: {manual}")

else:
    with st.form("manual"):
        c1, c2 = st.columns(2)
        step = c1.number_input("step (giờ)", min_value=1, value=100)
        ttype = c2.selectbox("type (loại giao dịch)", TYPES, index=4)
        amount = st.number_input("amount (số tiền)", min_value=0.0, value=50000.0)
        c3, c4 = st.columns(2)
        old_org = c3.number_input("oldbalanceOrg (số dư gửi trước)", min_value=0.0, value=100000.0)
        new_org = c4.number_input("newbalanceOrig (số dư gửi sau)", min_value=0.0, value=50000.0)
        c5, c6 = st.columns(2)
        old_dest = c5.number_input("oldbalanceDest (số dư nhận trước)", min_value=0.0, value=0.0)
        new_dest = c6.number_input("newbalanceDest (số dư nhận sau)", min_value=0.0, value=0.0)
        submitted = st.form_submit_button("Chạy qua pipeline")
    if submitted:
        one = pd.DataFrame([{
            "step": step, "type": ttype, "amount": amount,
            "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
            "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
        }])
        run_pipeline(one, "Nhập tay", None)

if st.session_state.log:
    st.markdown("#### Nhật ký phiên")
    log_df = pd.DataFrame(st.session_state.log)
    st.dataframe(log_df, use_container_width=True)
    labeled = log_df[log_df["Nhãn thật"].notna()]
    if len(labeled) > 0:
        tp = (labeled["Kết quả"] == "Bắt đúng gian lận").sum()
        fn = (labeled["Kết quả"] == "Bỏ sót gian lận").sum()
        fp = (labeled["Kết quả"] == "Báo động giả").sum()
        st.caption(
            f"Trên các giao dịch có nhãn thật: bắt đúng {tp} · bỏ sót {fn} · báo động giả {fp} "
            f"(tổng {len(labeled)} giao dịch đã đối chiếu)"
        )
    if st.button("Xóa nhật ký"):
        st.session_state.log = []
        st.rerun()
