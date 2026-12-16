# HUMG-QA

> Hệ thống hỏi–đáp tiếng Việt trên kho quy định, quy chế dành cho sinh viên
> Trường Đại học Mỏ – Địa chất (HUMG).

## 1. Mục tiêu

HUMG-QA cung cấp tìm kiếm và trả lời câu hỏi dựa trên các văn bản quy định của
HUMG. Hệ thống hiện hỗ trợ hai phương pháp truy xuất:

- **TF-IDF + cosine similarity**: mô hình chính, dễ giải thích và hiệu quả với
  các cụm từ pháp quy có tính đặc thù.
- **Word2Vec + cosine similarity**: mô hình so sánh, biểu diễn mỗi đoạn bằng
  vector trung bình các từ.

Ứng dụng giao diện được xây dựng bằng Streamlit và sử dụng trực tiếp các model
đã lưu trong thư mục \`models/\`.

## 2. Phạm vi dữ liệu

### 2.1. Kho văn bản

Metadata của kho nằm tại [\`data/metadata/documents.csv\`](data/metadata/documents.csv).
Các văn bản hiện có:

| Mã    | Nội dung                                                                                         |
| ------ | ------------------------------------------------------------------------------------------------- |
| DOC001 | Quy chế đào tạo đại học theo hệ thống tín chỉ                                          |
| DOC002 | Chuẩn trình độ ngoại ngữ và Công nghệ thông tin                                         |
| DOC003 | Sửa đổi, bổ sung quy định chuẩn đầu ra ngoại ngữ và CNTT                              |
| DOC004 | Xét, cấp học bổng khuyến khích học tập                                                    |
| DOC005 | Xét khen thưởng và cấp giấy khen cho sinh viên                                             |
| DOC006 | Học phí, miễn giảm học phí và hỗ trợ chi phí học tập theo Nghị định 81/2021/NĐ-CP |
| DOC007 | Khen thưởng sinh viên — nguồn tổng hợp tạm thời                                          |
| DOC008 | Kỷ luật sinh viên — nguồn tổng hợp tạm thời                                              |
| DOC009 | Đánh giá kết quả rèn luyện — nguồn tổng hợp tạm thời                                 |
| DOC010 | Học bổng cập nhật — nguồn tổng hợp tạm thời                                             |
| DOC011 | Học phí và BHYT — nguồn tổng hợp tạm thời                                                |

Dữ liệu thô nằm trong [\`data/raw_txt/\`](data/raw_txt/) và các bản PDF gốc
(nếu có) nằm trong [\`data/raw_pdf/\`](data/raw_pdf/). Dữ liệu sau chunking được
lưu tại [\`data/processed/chunks.csv\`](data/processed/chunks.csv).

### 2.2. Question bank

Question bank là [\`data/questions/question_bank_NLP_100_cau.xlsx\`](data/questions/question_bank_NLP_100_cau.xlsx), gồm:

- \`Development_70\`: 70 câu dùng để đánh giá truy xuất và chọn threshold.
- \`Test_30\`: 30 câu dùng cho đánh giá cuối cùng.
- \`Thong_ke\`: thống kê câu hỏi.
- \`Huong_dan\`: hướng dẫn và quy ước dữ liệu.

Các câu hỏi có \`Document_ID\`, \`Article_Section\`, \`Question_Type\` và các trường
metadata cần thiết để ánh xạ câu hỏi về chunk đúng.

### 2.3. Lưu ý về DOC007–DOC011

[\`data/raw_txt/tong-hop-quy-dinh-quy-che-humg-tam-thoi.txt\`](data/raw_txt/tong-hop-quy-dinh-quy-che-humg-tam-thoi.txt)
là bản tổng hợp tạm thời, không phải tập văn bản gốc chính thức. Hiện nội dung
này được đăng ký tạm thời cho cả DOC007–DOC011 để phục vụ phát triển và đánh giá.

Vì nguồn tổng hợp không có cấu trúc \`Điều/Khoản\` như văn bản pháp quy gốc,
[\`src/chunking.py\`](src/chunking.py) có fallback tạo chunk theo các phần/mục.
Khi có văn bản chính thức, cần thay metadata và file nguồn, sau đó chạy lại toàn
bộ pipeline trước khi sử dụng kết quả cho báo cáo chính thức.

## 3. Kiến trúc thư mục

\`\`\`text
humg-qa/
├── app.py                         # entry point Streamlit tương thích cũ
├── app/                           # giao diện Streamlit hiện tại
├── data/
│   ├── metadata/                  # metadata và hiệu chỉnh văn bản
│   ├── raw_txt/                   # văn bản đầu vào dạng TXT
│   ├── raw_pdf/                   # PDF gốc
│   ├── processed/chunks.csv       # corpus sau chunking
│   ├── questions/                 # question bank 100 câu
│   └── query_logs/                # log truy vấn nếu được bật
├── models/
│   ├── tfidf_model.joblib
│   └── word2vec_model.joblib
├── results/                       # metrics, chi tiết truy xuất, cấu hình frozen
├── scripts/                       # entry point pipeline
├── src/                           # logic tiền xử lý, chunking, retriever, đánh giá
└── tests/                         # kiểm thử tự động
\`\`\`

## 4. Môi trường và cài đặt

Môi trường đã kiểm tra trong lần chạy gần nhất:

- Windows
- Python 3.12.10 trong \`.venv\`
- Underthesea được bật cho tách từ tiếng Việt
- Các dependency chính được khai báo trong [\`requirements.txt\`](requirements.txt)

Khởi tạo môi trường:

\`\`\`powershell
py -3.12 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python check_environment.py
\`\`\`

Không đưa \`.venv/\` vào Git hoặc ZIP. Không thay thế các file \`.joblib\` hiện tại
trước khi có bản sao lưu nếu muốn bảo toàn kết quả cũ.

## 5. Pipeline xử lý dữ liệu

Pipeline chuẩn gồm các bước sau:

\`\`\`text
raw_txt + documents.csv
        │
        ▼
build_chunks.py
        │
        ▼
chunks.csv
        │
        ├── train TF-IDF  ──► tfidf_model.joblib
        └── train Word2Vec ► word2vec_model.joblib
                         │
                         ▼
                  Development_70
                         │
                         ▼
                  frozen thresholds
                         │
                         ▼
                     Test_30
\`\`\`

### 5.1. Chuẩn hóa và chunking

Chunking đọc metadata, làm sạch Unicode, tách theo \`Chương\`, \`Mục\`, \`Điều\`,
\`Khoản\`, phụ lục và các phần sửa đổi. Các trường quan trọng trong \`chunks.csv\`
gồm:

- \`chunk_id\`, \`doc_id\`, \`so_hieu\`, \`ten_van_ban\`;
- \`phan\`, \`chuong\`, \`muc\`, \`dieu\`, \`khoan\`, \`phu_luc\`;
- \`truy_xuat\`: cờ cho phép/không cho phép đưa chunk vào retrieval;
- \`noi_dung\`, \`text_for_index\`, \`trich_dan\`.

Chạy:

\`\`\`powershell
python scripts/build_chunks.py
\`\`\`

Kết quả hiện tại sau khi thêm nguồn tạm thời: **519 chunks**, trong đó **509
chunks** được đưa vào chỉ mục truy xuất; 10 chunks bị loại theo \`truy_xuat=0\`.

### 5.2. Tiền xử lý tiếng Việt

Quy trình dùng chung cho câu hỏi và corpus:

1. Chuẩn hóa Unicode NFC.
2. Chuẩn hóa khoảng trắng và ký tự điều khiển.
3. Chuyển chữ thường.
4. Loại dấu câu nhưng giữ chữ cái, chữ số và dấu tiếng Việt.
5. Tách từ bằng Underthesea nếu thư viện khả dụng.

Các từ phủ định và điều kiện như \`không\`, \`chưa\`, \`được\`, \`phải\`, \`chỉ\` không bị
loại bỏ vì có ý nghĩa quan trọng trong văn bản quy định.

## 6. Huấn luyện model

Huấn luyện TF-IDF:

\`\`\`powershell
python -m src.tfidf_retriever
\`\`\`

Huấn luyện Word2Vec:

\`\`\`powershell
python -m src.w2v_retriever
\`\`\`

Hai lệnh trên đọc \`data/processed/chunks.csv\` và ghi đè:

- [\`models/tfidf_model.joblib\`](models/tfidf_model.joblib)
- [\`models/word2vec_model.joblib\`](models/word2vec_model.joblib)

Word2Vec hiện dùng vector kích thước 200 và được huấn luyện trên 519 chunks.
TF-IDF hiện lập chỉ mục 509 chunks có thể truy xuất.

## 7. Phương pháp đánh giá

### 7.1. Development 70

Development được dùng để:

- tính Precision@k, Recall@k và MRR;
- kiểm tra mapping giữa \`Document_ID\`/\`Article_Section\` và gold chunks;
- chọn threshold cho quyết định có trả lời hay từ chối;
- không đọc \`Test_30\`.

Chạy đánh giá TF-IDF:

\`\`\`powershell
python scripts/evaluate_development.py
\`\`\`

Chạy đánh giá Word2Vec và bảng so sánh:

\`\`\`powershell
python scripts/evaluate_w2v.py
\`\`\`

Kết quả Development hiện tại:

| Chỉ số    | TF-IDF | Word2Vec |
| ----------- | -----: | -------: |
| Precision@1 | 0.4500 |   0.4167 |
| Recall@1    | 0.3477 |   0.3598 |
| Precision@3 | 0.2333 |   0.2056 |
| Recall@3    | 0.5189 |   0.5129 |
| Precision@5 | 0.1533 |   0.1500 |
| Recall@5    | 0.5538 |   0.5826 |
| MRR         | 0.5583 |   0.5156 |

Threshold được chọn từ Development:

| Model    |    Threshold |
| -------- | -----------: |
| TF-IDF   | \`0.144906\` |
| Word2Vec | \`0.787768\` |

### 7.2. Test 30

Test30 là đánh giá cuối cùng. Script chỉ nạp model đã lưu và threshold đã
đóng băng từ Development; không fit lại model và không tối ưu threshold trên
Test30.

\`\`\`powershell
python scripts/evaluate_test.py
\`\`\`

Kết quả Test30 hiện tại:

| Chỉ số                        | TF-IDF | Word2Vec |
| ------------------------------- | -----: | -------: |
| Precision@1                     | 0.5200 |   0.4000 |
| Recall@1                        | 0.3936 |   0.2873 |
| Precision@3                     | 0.2400 |   0.2000 |
| Recall@3                        | 0.5373 |   0.4673 |
| Precision@5                     | 0.1760 |   0.1600 |
| Recall@5                        | 0.6609 |   0.5909 |
| MRR                             | 0.6360 |   0.5073 |
| Top1 retrieval accuracy         | 0.5200 |   0.4000 |
| Answerability decision accuracy | 0.8000 |   0.8333 |
| In-scope answer coverage        | 0.8800 |   0.8400 |
| Out-of-scope rejection rate     | 0.4000 |   0.8000 |

Các file kết quả:

- [\`results/development_metrics.csv\`](results/development_metrics.csv)
- [\`results/development_retrieval_details.csv\`](results/development_retrieval_details.csv)
- [\`results/development_threshold_sweep.csv\`](results/development_threshold_sweep.csv)
- [\`results/development_w2v_metrics.csv\`](results/development_w2v_metrics.csv)
- [\`results/test30_metrics.csv\`](results/test30_metrics.csv)
- [\`results/test30_retrieval_details.csv\`](results/test30_retrieval_details.csv)
- [\`results/test30_frozen_config.json\`](results/test30_frozen_config.json)

## 8. Chạy kiểm thử

\`\`\`powershell
python -m pytest
\`\`\`

Lần chạy gần nhất: **3 tests passed**.

Các kiểm thử hiện có kiểm tra import ứng dụng và hành vi tiền xử lý. Sau khi
thay đổi parser, metadata hoặc model, cần chạy lại cả pytest và pipeline đánh
giá.

## 9. Chạy ứng dụng

Từ thư mục \`humg-qa/\`:

### Chạy nhanh trên Windows

Sao chép và chạy lần lượt hai lệnh sau trong PowerShell:

```powershell
.\setup_windows.bat
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Lệnh đầu tiên tạo môi trường `.venv`, cài các thư viện trong
`requirements.txt` và kiểm tra các model đã lưu. Lệnh thứ hai khởi động ứng
dụng tại địa chỉ `http://localhost:8501`.

### Khởi động ứng dụng sau khi đã cài đặt

```powershell
streamlit run app.py
```

Hoặc dùng Python trong môi trường đã cấu hình:

\`\`\`powershell
.venv\\Scripts\\python.exe -m streamlit run app.py
\`\`\`

API trả lời chính nằm trong [\`src/answer.py\`](src/answer.py). Kết quả trả lời
bao gồm \`answered\`, \`answer\`, \`best_similarity\`, \`threshold\`, \`method\`,
\`sources\` và \`retrieved\`.

## 10. Quy trình cập nhật dữ liệu

Khi thêm hoặc thay thế văn bản:

1. Đặt file TXT vào \`data/raw_txt/\` và PDF gốc vào \`data/raw_pdf/\` nếu có.
2. Cập nhật \`data/metadata/documents.csv\` với \`doc_id\` và \`file_txt\` đúng.
3. Nếu cần, thêm hiệu chỉnh vào \`data/metadata/txt_corrections.csv\` thay vì sửa
   trực tiếp bản gốc.
4. Chạy lại \`python scripts/build_chunks.py\`.
5. Huấn luyện lại cả TF-IDF và Word2Vec.
6. Chạy lại Development 70.
7. Cập nhật frozen thresholds từ Development.
8. Chạy Test30 một lần để ghi nhận kết quả cuối.
9. Chạy \`python -m pytest\`.

Không dùng Test30 để điều chỉnh model, chunking hoặc threshold. Nếu thay đổi
nguồn DOC007–DOC011 từ bản tổng hợp sang văn bản gốc, các kết quả hiện tại phải
được xem là kết quả tạm thời và cần đánh giá lại toàn bộ.

## 11. Giới hạn hiện tại

- DOC007–DOC011 đang dùng một nguồn tổng hợp tạm thời và được đăng ký cho năm
  mã document để phục vụ phát triển.
- Nguồn tổng hợp không có đầy đủ cấu trúc Điều/Khoản và không thay thế văn bản
  pháp lý gốc.
- Kết quả Test30 phản ánh corpus hiện tại, bao gồm nguồn tạm thời nói trên.
- Threshold của hai model khác nhau và phải được giữ đúng theo
  [\`results/test30_frozen_config.json\`](results/test30_frozen_config.json).

## 12. Tài liệu tham chiếu mã nguồn

- [\`src/preprocess.py\`](src/preprocess.py): chuẩn hóa và tách từ.
- [\`src/chunking.py\`](src/chunking.py): tạo chunks và metadata truy xuất.
- [\`src/tfidf_retriever.py\`](src/tfidf_retriever.py): TF-IDF retriever.
- [\`src/w2v_retriever.py\`](src/w2v_retriever.py): Word2Vec retriever.
- [\`src/evaluate.py\`](src/evaluate.py): Development 70.
- [\`src/evaluate_w2v.py\`](src/evaluate_w2v.py): đánh giá Word2Vec.
- [\`src/evaluate_test.py\`](src/evaluate_test.py): Test30 frozen evaluation.
- [\`src/answer.py\`](src/answer.py): answer engine dùng cho ứng dụng.
