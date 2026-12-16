import streamlit as st

def render_header():
    st.markdown("""
    <div class="hero">
      <h1 style="margin:0">HUMG · Hệ thống hỏi đáp quy chế</h1>
      <p class="muted" style="margin:.5rem 0 0">
        Tra cứu thông tin từ các văn bản quy định, quy chế của Trường Đại học
        Mỏ – Địa chất.
      </p>
    </div>
    """, unsafe_allow_html=True)

def render_answer(result):
    st.subheader("Câu trả lời")
    if result.get("answered"):
        st.success("Đã tìm thấy nội dung đạt ngưỡng tương đồng.")
    else:
        st.warning("Chưa tìm thấy nội dung đủ phù hợp để trả lời.")

    st.markdown('<div class="answer-box">', unsafe_allow_html=True)
    st.write(result.get("answer", "Không có nội dung trả lời."))
    st.markdown("</div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Similarity cao nhất", f'{result.get("best_similarity", 0.0):.4f}')
    c2.metric("Ngưỡng áp dụng", f'{result.get("threshold", 0.0):.4f}')
    c3.metric("Phương pháp", str(result.get("method", "")).upper())

    sources = result.get("sources") or []
    retrieved = result.get("retrieved") or []

    if sources:
        st.subheader("Nguồn được sử dụng để trả lời")
        _render_sources(sources)
    elif retrieved:
        st.subheader("Các kết quả tìm thấy nhưng chưa đạt ngưỡng")
        st.caption("Các kết quả dưới đây chỉ mang tính tham khảo, không được dùng làm câu trả lời.")
        _render_sources(retrieved)

def _render_sources(items):
    for item in items:
        title = item.get("ten_van_ban") or "Không rõ tên văn bản"
        number = item.get("so_hieu") or "Không rõ số hiệu"
        rank = item.get("rank", "?")
        score = float(item.get("similarity", 0.0))
        with st.expander(f'#{rank} · {title} ({number}) · {score:.4f}', expanded=(rank == 1)):
            st.markdown(f'**Vị trí:** {item.get("vi_tri") or "Chưa có thông tin"}')
            st.markdown(f'**Nội dung đoạn văn bản:**')
            st.write(item.get("noi_dung") or "Không có nội dung.")
            metadata = item.get("metadata") or {}
            if metadata:
                st.markdown("**Thông tin văn bản:**")
                for key, value in metadata.items():
                    st.markdown(f"- **{key}:** {value}")
            if item.get("trich_dan"):
                st.caption(f'Trích dẫn: {item["trich_dan"]}')
