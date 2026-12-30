"""Làm sạch và tách đoạn văn bản quy chế theo Điều/Khoản.

Chạy từ thư mục gốc dự án:   python src/chunking.py
Đầu vào : data/raw_txt/*.txt, data/metadata/documents.csv,
          data/metadata/txt_corrections.csv (đính chính, không sửa file gốc)
Đầu ra  : data/processed/chunks.csv
"""
import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

MAX_WORDS = 250        # đoạn dài hơn sẽ được tách tiếp theo điểm/dòng
WHOLE_ARTICLE = 120    # Điều ngắn hơn thì giữ nguyên, không tách Khoản
MAX_LEAD = 60          # dòng đầu dài hơn là nội dung, không lặp lại như câu dẫn

RE_PART = re.compile(r"^={20,}\s*$", re.M)
RE_SUB = re.compile(r"^-{40,}\s*$", re.M)   # chỉ gạch dài; gạch ngắn ở quốc hiệu bị bỏ qua
RE_ARTICLE = re.compile(r"^Điều\s+(\d+)\s*[.:]\s*(.*)$")   # nhận cả "Điều 5." và "Điều 5:"
RE_CHAPTER = re.compile(r"^(Chương\s+[IVXLC]+|Mục\s+\d+)\s*$")
RE_APPENDIX = re.compile(r"^(?:Phụ lục|PHỤ LỤC)\b\s*([0-9]+[a-z]?|[IVX]+)?")
RE_AMEND_PART = re.compile(r"^Phụ lục\s+\d+\s*:\s*Sửa đổi")
RE_AMEND_ITEM = re.compile(r"^\d+\.\s+(?:Điều\s+(\d+)\s*[.:]\s*(.*)|(Tên Quy định.*)|(Phụ lục.*))$")
RE_AMEND_OP = re.compile(r"^-\s*(Sửa đổi|Bổ sung|Bãi bỏ|Chuyển)\s+Khoản\s+(\d+[a-z]?(?:\s*,\s*\d+)*)")
RE_CLAUSE = re.compile(r"^(- )?(\d+)\.\s")
RE_MOVE = re.compile(r"^-\s*Chuyển\s+Khoản\s+\d+[a-z]?\s+thành\s+Khoản\s+(\d+[a-z]?)", re.M)
RE_POINT = re.compile(r"^([a-zđ])[\).]\s")
RE_TABLE_ROW = re.compile(r"^(\d+\)\s|- STT\s+\d+)")

FIELDS = ["chunk_id", "doc_id", "so_hieu", "ten_van_ban", "phan", "loai_doan",
          "chuong", "muc", "dieu", "tieu_de_dieu", "khoan", "phu_luc",
          "thao_tac_sua_doi", "dieu_khoan_bi_tac_dong", "bi_sua_doi_boi",
          "truy_xuat", "so_tu", "noi_dung", "text_for_index", "trich_dan"]


# ---------------------------------------------------------------- làm sạch
def strip_latex(s):
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1) / (\2)", s)
    # công thức tổng còn lồng ngoặc: đổi phần còn lại
    s = s.replace("\\frac", "").replace("}{", "} / {")
    for a, b in (("\\times", "×"), ("\\sum", "Σ"), ("\\ge", "≥"), ("\\le", "≤")):
        s = s.replace(a, b)
    s = re.sub(r"\^\{([^{}]*)\}", r"\1", s)
    return s.replace("$", "")


def clean(text):
    text = unicodedata.normalize("NFC", text.replace("\ufeff", ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if "$" in line:
            line = strip_latex(line)
        lines.append(line)
    return "\n".join(lines)


def apply_corrections(name, text, corrections):
    for c in corrections:
        if c["file_txt"] != name:
            continue
        old, new = (unicodedata.normalize("NFC", c[k].replace("\\n", "\n")) for k in ("tim", "thay"))
        n = text.count(old)
        if n == 1:
            text = text.replace(old, new)
        elif new not in text:
            print(f"[CẢNH BÁO] {name}: đính chính khớp {n} chỗ, bỏ qua: {c['ly_do']}", file=sys.stderr)
    return text


def nonempty(text):
    return [l for l in text.split("\n") if l]


def n_words(lines):
    return sum(len(l.split()) for l in lines)


def cut_signature(lines):
    """Bỏ khối 'Nơi nhận' và chữ ký ở cuối phần."""
    for i, l in enumerate(lines):
        if l.startswith("Nơi nhận"):
            return lines[:i]
    return lines


# ---------------------------------------------------------------- tách đoạn dài
def split_long(lines, max_words=MAX_WORDS):
    """Tách theo điểm a), b)...; điểm vẫn quá dài thì tách theo dòng.
    Mỗi mảnh lặp lại câu dẫn (và dòng 'Đơn vị:') để không mất ngữ cảnh.
    Một dòng đơn lẻ không bị cắt giữa chừng."""
    if n_words(lines) <= max_words or len(lines) < 3:
        return [lines]
    head, body = lines[0], lines[1:]
    blocks = []
    for l in body:
        if RE_POINT.match(l) or not blocks:
            blocks.append([l])
        else:
            blocks[-1].append(l)
    units = []                       # (ngữ cảnh lặp lại, các dòng)
    for b in blocks:
        if n_words(b) <= max_words:
            units.append(([], b))
            continue
        ctx = [b[0]] + [x for x in b[1:] if x.startswith("Đơn vị")]
        for x in b:
            units.append(([] if x in ctx else ctx, [x]))
    pieces, cur = [], [head]
    for ctx, u in units:
        if len(cur) > 1 and n_words(cur) + n_words(u) > max_words:
            pieces.append(cur)
            cur = [head] + [c for c in ctx if c != head]
        cur += u
    pieces.append(cur)
    too_long = any(n_words(p) > max_words * 1.3 for p in pieces)
    if too_long and len(head.split()) > MAX_LEAD:
        # dòng đầu quá dài làm mảnh vẫn lớn: tách riêng nó, các mảnh sau chỉ lặp
        # phần mở đầu đến dấu ":" (nếu ngắn)
        intro, colon, _ = head.partition(":")
        short = intro + colon if colon and len(intro.split()) <= MAX_LEAD else ""
        return [[head]] + split_long([short] + body, max_words)
    return pieces


def split_clauses(lines):
    """Trả về (câu dẫn của Điều, [(số khoản, dòng)]). Số khoản phải liên tục.
    Dạng '- 6. ...' (có trong bản gốc QĐ 2346, Điều 15) chỉ nhận khi nối tiếp khoản trước."""
    lead, clauses, prev = [], [], 0
    for l in lines:
        m = RE_CLAUSE.match(l)
        if m and int(m.group(2)) == prev + 1 and (not m.group(1) or prev):
            prev += 1
            clauses.append((str(prev), [l]))
        elif clauses:
            clauses[-1][1].append(l)
        else:
            lead.append(l)
    return lead, clauses


# ---------------------------------------------------------------- các quy tắc
class Doc:
    def __init__(self, meta):
        self.meta, self.chunks, self.ids = meta, [], set()

    def add(self, key, lines, label, cite, **kw):
        base = f"{self.meta['doc_id']}_{key}"
        cid, i = base, 2
        while cid in self.ids:
            cid, i = f"{base}_{i}", i + 1
        self.ids.add(cid)
        body = "\n".join(lines).strip()
        row: dict[str, Any] = dict.fromkeys(FIELDS, "")
        row.update(kw)
        row.update(chunk_id=cid, doc_id=self.meta["doc_id"], so_hieu=self.meta["so_hieu"],
                   ten_van_ban=self.meta["ten_van_ban"], noi_dung=body,
                   so_tu=len(body.split()),
                   text_for_index=f"{self.meta['ten_van_ban']}. {label}\n{body}",
                   trich_dan=f"{cite}, {self.meta['so_hieu']}")
        row["truy_xuat"] = kw.get("truy_xuat", 1)
        self.chunks.append(row)


PART_NAME = {"quyet_dinh": "Quyết định ban hành", "ngoai_ngu": "Quy định ngoại ngữ",
             "cntt": "Quy định CNTT", "chinh": ""}


def emit_article(doc, phan, ctx, num, title, lines):
    base = dict(phan=phan, chuong=ctx["chuong"], muc=ctx["muc"], dieu=num, tieu_de_dieu=title)
    head = f"Điều {num}. {title}".strip()
    part = PART_NAME[phan]
    label = " - ".join(x for x in (part, head if len(head) < 150 else f"Điều {num}") if x)
    # đoạn tách theo Khoản không chứa tiêu đề trong nội dung, nên nhãn phải giữ đủ tiêu đề
    full_label = " - ".join(x for x in (part, head) if x)
    cite = f"Điều {num}" + (f" ({part})" if part else "")
    key = f"{phan}_D{num}"
    lead, clauses = split_clauses(lines)
    if not clauses:                     # ví dụ QĐ 703: chỉ có a), b), c)
        pieces = split_long([head] + lines)
        for p in pieces:
            doc.add(key, p, label, cite, loai_doan="dieu", **base)
        return
    if n_words(lines) <= WHOLE_ARTICLE:
        doc.add(key, [head] + lines, label, cite, loai_doan="dieu", **base)
        return
    if n_words(lead) > 60:
        for p in split_long([head] + lead):
            doc.add(f"{key}_dan", p, label, cite, loai_doan="dieu", **base)
        lead = []
    for k, cl in clauses:
        for p in split_long(cl):
            doc.add(f"{key}_K{k}", lead + p, f"{full_label} - Khoản {k}",
                    f"Khoản {k} {cite}", loai_doan="khoan", khoan=k, **base)


def parse_body(doc, lines, phan):
    ctx = {"chuong": "", "muc": ""}
    art, buf, pending = None, [], None

    def flush():
        nonlocal art, buf
        if art:
            emit_article(doc, phan, ctx, art[0], art[1], buf)
        art, buf = None, []

    for l in cut_signature(lines):
        m = RE_ARTICLE.match(l)
        if RE_CHAPTER.match(l):
            flush()
            pending = "muc" if l.startswith("Mục") else "chuong"
            ctx[pending] = l
            if pending == "chuong":
                ctx["muc"] = ""
        elif m:
            flush()
            pending = None
            art = (m.group(1), m.group(2).strip())
        elif pending and l == l.upper():    # tên Chương/Mục, có thể nhiều dòng
            ctx[pending] += " " + l
        elif art:
            buf.append(l)
        # còn lại là quốc hiệu, căn cứ... trước Điều 1: đã có trong documents.csv
    flush()


def parse_amendment(doc, lines):
    """Văn bản sửa đổi: mỗi thao tác 'Sửa đổi/Bổ sung/Bãi bỏ/Chuyển Khoản' là một đoạn."""
    phan = "cntt" if re.search(r"CNTT|Công nghệ thông tin", lines[0]) else "ngoai_ngu"
    items = []
    for l in lines[1:]:
        m = RE_AMEND_ITEM.match(l)
        if m:
            items.append((m, []))
        elif items:
            items[-1][1].append(l)
    for m, body in items:
        if m.group(4):                  # dòng "9. Phụ lục 1a, 1b, 2": nội dung ở phần sau
            continue
        num, title = m.group(1) or "", (m.group(2) or m.group(3) or "").strip()
        lead, ops = [], []
        for l in body:
            if re.match(r"^-\s*(Sửa đổi|Bổ sung|Bãi bỏ|Chuyển)\b", l):
                ops.append([l])
            elif ops:
                ops[-1].append(l)
            else:
                lead.append(l)
        for op in ops or [lead]:
            om = RE_AMEND_OP.match(op[0]) if op else None
            action = om.group(1) if om else "Thay thế nội dung"
            khoan = re.sub(r"\s", "", om.group(2)) if om else ""
            target = "" if not num else f"Điều {num}" + (f" Khoản {khoan}" if khoan else "")
            heading = f"Sửa đổi {PART_NAME[phan]}: " + (f"Điều {num}. {title}" if num else title)
            for p in split_long([heading] + (lead if ops else []) + op):
                doc.add(f"SD_{phan}_D{num or 0}_K{khoan.replace(',', '-') or 0}", p, heading,
                        f"{target or title} (Phụ lục sửa đổi {PART_NAME[phan]})",
                        phan=phan, loai_doan="sua_doi", dieu=num, tieu_de_dieu=title,
                        khoan=khoan if action != "Bổ sung" else "",
                        thao_tac_sua_doi=action, dieu_khoan_bi_tac_dong=target)


def parse_appendix(doc, lines, phan):
    """Phụ lục: không tách theo Điều. Bảng tách theo hàng, lặp lại tiêu đề và ghi chú.
    Mẫu đơn/biểu được gắn truy_xuat=0."""
    lines = cut_signature(lines)
    m = RE_APPENDIX.match(lines[0])
    name = (m.group(1) or "") if m else ""
    whole = "\n".join(lines)
    is_form = "......" in whole or "Các cột:" in whole
    title_end = 2 if len(lines) > 1 and lines[1] == lines[1].upper() else 1
    title = " ".join(lines[:title_end])
    note_at = next((i for i, l in enumerate(lines) if l.startswith("Ghi chú")), len(lines))
    body, notes = lines[title_end:note_at], lines[note_at:]
    rows, intro = [], []
    for l in body:
        if RE_TABLE_ROW.match(l):
            rows.append([l])
        elif rows:
            rows[-1].append(l)
        else:
            intro.append(l)
    if is_form or not rows or n_words(lines) <= MAX_WORDS:
        pieces = [lines] if is_form else split_long(lines)
    else:
        pieces = [[title] + intro + r + notes for r in rows]
    for p in pieces:
        doc.add(f"{phan}_PL{name or 'x'}", p, title[:200],
                f"Phụ lục {name}".strip() + (f" ({PART_NAME[phan]})" if PART_NAME[phan] else ""),
                phan=phan, phu_luc=name, loai_doan="mau_bieu" if is_form else "phu_luc",
                truy_xuat=0 if is_form else 1)


def parse_document(meta, text):
    doc = Doc(meta)
    phan, in_appendix_block = "chinh", False
    for part in RE_PART.split(text):
        for seg in RE_SUB.split(part):
            lines = nonempty(seg)
            if not lines:
                continue
            if RE_AMEND_PART.match(lines[0]):
                parse_amendment(doc, lines)
                phan = "cntt" if "CNTT" in lines[0] else "ngoai_ngu"
                continue
            if RE_APPENDIX.match(lines[0]):
                parse_appendix(doc, lines, phan)
                continue
            first = next((i for i, l in enumerate(lines) if RE_ARTICLE.match(l)), len(lines))
            header = "\n".join(lines[:first]).upper()
            if "QUYẾT ĐỊNH:" in header:
                phan = "quyet_dinh"
            elif "QUY ĐỊNH" in header and "NGOẠI NGỮ" in header:
                phan = "ngoai_ngu"
            elif "QUY ĐỊNH" in header and "CÔNG NGHỆ THÔNG TIN" in header:
                phan = "cntt"
            else:
                phan = "chinh"
            if first == len(lines):
                # Nguồn tổng hợp tạm thời có cấu trúc theo PHẦN/MỤC, không có
                # Điều/Khoản như văn bản gốc. Vẫn giữ phần này làm một chunk
                # để có thể tra cứu tạm thời cho đến khi thay bằng văn bản gốc.
                if meta.get("tinh_trang") == "Còn hiệu lực tạm thời":
                    doc.add(
                        f"tong_hop_{len(doc.chunks) + 1}",
                        lines,
                        lines[0][:200],
                        "Nguồn tổng hợp tạm thời",
                        phan="chinh",
                        loai_doan="tong_hop",
                    )
                else:
                    print(f"[CẢNH BÁO] {meta['file_txt']}: bỏ qua phần không có Điều: {lines[0][:60]}",
                          file=sys.stderr)
            parse_body(doc, lines, phan)
    return doc.chunks


def link_amendments(chunks, base_id="DOC002", amend_id="DOC003"):
    """Đánh dấu đoạn của QĐ 1164 có sửa đổi liên quan, để lúc trả lời lấy kèm.
    Số Khoản trong lệnh sửa đổi là số của bản cũ.
    - Nội dung 'Bổ sung': gắn với mọi đoạn của cùng Điều.
    - 'Chuyển Khoản X thành Khoản Y' mà không lệnh nào nhắc tới Khoản Y cũ:
      Khoản Y cũ bị chiếm số, gắn với mọi lệnh sửa của Điều đó để đối chiếu."""
    amends = [c for c in chunks if c["doc_id"] == amend_id]
    named, destinations = {}, set()
    for a in amends:
        if a["loai_doan"] != "sua_doi":
            continue
        art = (a["phan"], a["dieu"])
        if a["thao_tac_sua_doi"] != "Bổ sung" and a["khoan"]:
            named.setdefault(art, set()).update(a["khoan"].split(","))
        move = RE_MOVE.search(a["noi_dung"])
        if move:
            destinations.add(art + (move.group(1),))
    displaced = {d for d in destinations if d[2] not in named.get(d[:2], set())}
    for c in chunks:
        if c["doc_id"] != base_id:
            continue
        hits = []
        for a in amends:
            if a["phan"] != c["phan"]:
                continue
            if c["phu_luc"]:
                if c["phu_luc"] in ("1a", "1b", "2") and a["phu_luc"] in ("1a", "1b", "2"):
                    hits.append(a["chunk_id"])
            elif a["loai_doan"] == "sua_doi" and c["dieu"] and a["dieu"] == c["dieu"]:
                old = a["khoan"].split(",") if a["khoan"] else []
                if (not old or not c["khoan"] or c["khoan"] in old
                        or (c["phan"], c["dieu"], c["khoan"]) in displaced):
                    hits.append(a["chunk_id"])
        c["bi_sua_doi_boi"] = ";".join(hits)


def check_articles(name, chunks):
    """Số Điều trong mỗi phần phải liên tục từ 1."""
    seen = {}
    for c in chunks:
        if c["dieu"] and c["loai_doan"] != "sua_doi":
            seen.setdefault(c["phan"], set()).add(int(c["dieu"]))
    for phan, nums in seen.items():
        missing = sorted(set(range(1, max(nums) + 1)) - nums)
        print(f"  {phan:11s} {len(nums)} Điều" + (f"  THIẾU: {missing}" if missing else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=Path(__file__).resolve().parents[1], type=Path)
    root = ap.parse_args().root
    meta_dir = root / "data" / "metadata"

    def read_csv(p):
        with open(p, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    corr_path = meta_dir / "txt_corrections.csv"
    corrections = read_csv(corr_path) if corr_path.exists() else []
    all_chunks = []
    for meta in read_csv(meta_dir / "documents.csv"):
        path = root / "data" / "raw_txt" / meta["file_txt"]
        if not path.exists():
            sys.exit(f"Không tìm thấy {path}")
        text = apply_corrections(path.name, clean(path.read_text(encoding="utf-8-sig")), corrections)
        # lấy số hiệu đúng nếu có đính chính
        for c in corrections:
            if c["file_txt"] == path.name and c["tim"].startswith("Số:"):
                meta["so_hieu"] = c["thay"].replace("Số:", "").replace(" ", "")
        chunks = parse_document(meta, text)
        print(f"{meta['doc_id']}: {len(chunks)} đoạn")
        check_articles(path.name, chunks)
        all_chunks += chunks
    link_amendments(all_chunks)
    out = root / "data" / "processed" / "chunks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:   # utf-8-sig để mở bằng Excel
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_chunks)
    long_ones = [c["chunk_id"] for c in all_chunks if c["so_tu"] > MAX_WORDS * 1.3 and c["truy_xuat"]]
    print(f"Tổng: {len(all_chunks)} đoạn -> {out}")
    print(f"Đoạn dài hơn {int(MAX_WORDS * 1.3)} từ: {long_ones}")


if __name__ == "__main__":
    main()
