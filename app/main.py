import streamlit as st
from src.answer import AnswerEngine, DEFAULT_THRESHOLDS
from app.components import render_header, render_answer
from app.sidebar import render_sidebar
from app.styles import load_styles

@st.cache_resource(show_spinner="Đang nạp mô hình và kho dữ liệu...")
def get_engine(method):
    return AnswerEngine(method=method)

def run():
    st.set_page_config(
        page_title="HUMG · Hệ thống hỏi đáp quy chế",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    load_styles()
    render_header()

    method, threshold, top_k = render_sidebar(DEFAULT_THRESHOLDS)

    question = st.text_area(
        "Nhập câu hỏi của bạn",
        placeholder="Ví dụ: Điều kiện để được xét tốt nghiệp là gì?",
        height=110,
        key="question_input",
    )
    submitted = st.button("Tra cứu quy chế", type="primary", width="stretch")

    if submitted:
        if not question.strip():
            st.warning("Vui lòng nhập câu hỏi trước khi tra cứu.")
            return
        try:
            engine = get_engine(method)
            with st.spinner("Đang tìm kiếm trong kho văn bản..."):
                result = engine.answer(
                    question=question.strip(),
                    top_k=top_k,
                    threshold=threshold,
                )
            st.session_state["last_result"] = result
            st.session_state["last_question"] = question.strip()
        except FileNotFoundError as exc:
            st.error("Không tìm thấy tệp mô hình hoặc dữ liệu cần thiết.")
            st.exception(exc)
            return
        except Exception as exc:
            st.error("Đã xảy ra lỗi khi xử lý câu hỏi.")
            st.exception(exc)
            return

    result = st.session_state.get("last_result")
    if result:
        st.divider()
        st.caption(f'Câu hỏi: {st.session_state.get("last_question", "")}')
        render_answer(result)

    with st.expander("Lưu ý về kết quả"):
        st.write(
            "Câu trả lời được trích xuất từ các đoạn văn bản truy xuất được. "
            "Hãy kiểm tra tên văn bản, số hiệu và vị trí điều khoản trước khi "
            "sử dụng thông tin. Khi không có đoạn đạt ngưỡng, hệ thống sẽ từ "
            "chối trả lời thay vì tự suy diễn."
        )
