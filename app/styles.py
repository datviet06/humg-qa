import streamlit as st

def load_styles():
    st.markdown("""
    <style>
      .block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {padding: 1.4rem 1.6rem; border: 1px solid rgba(128,128,128,.25);
             border-radius: 16px; margin-bottom: 1.2rem;}
      .muted {opacity: .72; font-size: .92rem;}
      .answer-box {padding: 1.2rem 1.3rem; border-radius: 12px;
                   border: 1px solid rgba(128,128,128,.25);}
      .source-title {font-weight: 650; margin-bottom: .25rem;}
    </style>
    """, unsafe_allow_html=True)
