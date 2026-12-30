import streamlit as st

METHODS = {
    "TF-IDF": "tfidf",
    "Word2Vec": "w2v",
}

def render_sidebar(default_thresholds):
    with st.sidebar:
        st.header("Cấu hình tìm kiếm")
        method_label = st.radio("Phương pháp truy xuất", list(METHODS), index=0)
        method = METHODS[method_label]

        threshold = st.slider(
            "Ngưỡng tương đồng",
            min_value=0.0,
            max_value=1.0,
            value=float(default_thresholds[method]),
            step=0.001,
            format="%.2f",
            key=f"threshold_{method}_v2",
            help="Chỉ các đoạn có similarity đạt ngưỡng mới được dùng để tạo câu trả lời."
        )
        top_k = st.number_input(
            "Số kết quả truy xuất tối đa",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )
        st.divider()
        st.caption("Nguồn trả lời: kho văn bản quy định, quy chế HUMG.")
        st.caption("Hệ thống không tự tạo quy định ngoài nội dung truy xuất.")
    return method, float(threshold), int(top_k)
