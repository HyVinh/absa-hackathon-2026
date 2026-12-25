import argparse
from collections import Counter
import csv
from difflib import SequenceMatcher
from pathlib import Path
import random
import re
from statistics import median
import unicodedata


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ASPECTS = ("nhan_vien", "sach_se", "vi_tri", "phong", "gia_tri", "an_uong", "tien_nghi")
LABELS = [f"{aspect}_{suffix}" for aspect in ASPECTS for suffix in ("nhac", "khen", "che")]
META = ["id", "src_id", "src_fold", "kieu", "text"]
FIELDS = META + LABELS
WEAK = ("vi_tri_che", "gia_tri_che", "tien_nghi_che", "tien_nghi_khen")
TOKEN = re.compile(r"\[(?:TEN|SO|EMAIL|URL)\]")
VIETNAMESE_MARKED = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != fields:
            raise ValueError(f"{path.name}: tên hoặc thứ tự cột sai, cần {fields}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path.name}: số ô trên một dòng không khớp header")
    return rows


def load_sources():
    rows = read_csv(DATA / "train.csv", ["id", "text"] + LABELS)
    source = {row["id"]: row for row in rows}
    with (DATA / "folds.csv").open(encoding="utf-8-sig", newline="") as file:
        folds_rows = list(csv.DictReader(file))
    folds = {row["id"]: row["fold"] for row in folds_rows}
    if len(source) != len(rows) or len(folds) != len(folds_rows):
        raise ValueError("ID nguồn trùng trong train.csv hoặc folds.csv")
    if set(source) != set(folds) or set(folds.values()) != set("01234"):
        raise ValueError("ID train/folds không khớp hoặc fold sai")
    return source, folds


def priority(row):
    if any(row[label] == "1" for label in WEAK):
        return 0
    if any(row[label] == "1" for label in LABELS if label.endswith("_che")):
        return 1
    return 2


def canonical(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def similarity(source, generated):
    raw = SequenceMatcher(None, source, generated, autojunk=False).ratio()
    normalized = SequenceMatcher(None, canonical(source), canonical(generated), autojunk=False).ratio()
    return max(raw, normalized)


def validate(rows, source, folds, skipped):
    errors = []
    groups = {}
    seen_ids = set()
    source_texts = {canonical(row["text"]) for row in source.values()}
    seen_texts = set()
    for row in rows:
        row_id, src, variant, text = (row[key] for key in ("id", "src_id", "kieu", "text"))
        if row_id in seen_ids:
            errors.append(f"{row_id}: trùng ID")
        seen_ids.add(row_id)
        if src not in source:
            errors.append(f"{row_id}: src_id không có trong train")
            continue
        original = source[src]
        groups.setdefault(src, []).append(variant)
        if variant not in {"A", "B"} or row_id != f"cx_{src}_{variant}":
            errors.append(f"{row_id}: sai ID hoặc kiểu A/B")
        if row["src_fold"] != folds[src]:
            errors.append(f"{row_id}: sai fold nguồn")
        if any(row[column] != original[column] for column in LABELS):
            errors.append(f"{row_id}: 21 nhãn không khớp nguồn")
        normalized = canonical(text)
        if not normalized or normalized in source_texts or normalized in seen_texts:
            errors.append(f"{row_id}: văn bản rỗng hoặc trùng nguồn/bản viết lại khác")
        seen_texts.add(normalized)
        score = similarity(original["text"], text)
        if score >= 0.9:
            errors.append(f"{row_id}: độ tương đồng {score:.4f} ≥ 0,9, cần viết lại")
        if Counter(TOKEN.findall(text)) != Counter(TOKEN.findall(original["text"])):
            errors.append(f"{row_id}: token ẩn danh khác nguồn về loại hoặc số lần")
        if variant == "A" and not 0.7 <= len(text.split()) / max(1, len(original["text"].split())) <= 1.3:
            errors.append(f"{row_id}: độ dài A ngoài ±30% tính theo từ cách nhau bằng khoảng trắng")
    for src, variants in groups.items():
        if sorted(variants) != ["A", "B"]:
            errors.append(f"{src}: cần đúng một bản A và một bản B")
    if len(skipped) != len(set(skipped)):
        errors.append("codex_bo_qua.txt có ID trùng")
    for src in skipped:
        if src not in source or src in groups:
            errors.append(f"{src}: ID bỏ qua sai hoặc đã có bản viết lại")
    return errors


def describe(rows, source, skipped):
    paired = {row["src_id"] for row in rows}
    pending = len(source) - len(paired) - len(skipped)
    print(f"Nguồn train: {len(source)} | có đủ A/B: {len(paired)} | dòng sinh: {len(rows)}")
    print(f"Nguồn bỏ qua: {len(skipped)} | chưa xử lý: {pending}")
    print(f"Nguồn có A/B thuộc nhóm ưu tiên: {sum(priority(source[src]) == 0 for src in paired)}")
    if rows:
        total_unmarked = 0
        for variant in ("A", "B"):
            group = [row for row in rows if row["kieu"] == variant]
            unmarked = sum(not VIETNAMESE_MARKED.search(canonical(row["text"])) for row in group)
            total_unmarked += unmarked
            print(f"Bản {variant} không dấu: {unmarked}/{len(group)} ({unmarked / len(group):.1%})")
        print(f"Toàn bộ bản không dấu: {total_unmarked}/{len(rows)} ({total_unmarked / len(rows):.1%})")
        print("Độ dài trung vị (từ): "
              f"sinh {median(len(row['text'].split()) for row in rows):g}, "
              f"nguồn tương ứng {median(len(source[src]['text'].split()) for src in paired):g}, "
              f"train {median(len(row['text'].split()) for row in source.values()):g}")
    for label in LABELS:
        print(f"{label}: {sum(row[label] == '1' for row in rows)}")
    return pending


def main():
    parser = argparse.ArgumentParser(description="Kiểm tra dữ liệu viết lại TRAIN của Codex.")
    parser.add_argument("--require-complete", action="store_true", help="Báo lỗi nếu vẫn còn nguồn chưa xử lý")
    parser.add_argument("--examples", action="store_true", help="In tối đa 10 bộ gốc/A/B theo seed 42")
    parser.add_argument("--next-sources", type=int, default=0, help="In N nguồn chưa xử lý theo thứ tự ưu tiên")
    args = parser.parse_args()
    if args.next_sources < 0:
        parser.error("--next-sources cần là số không âm")
    source, folds = load_sources()
    rows = read_csv(DATA / "du_lieu_them_codex.csv", FIELDS)
    skipped = (DATA / "codex_bo_qua.txt").read_text(encoding="utf-8").splitlines()
    errors = validate(rows, source, folds, skipped)
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    pending = describe(rows, source, skipped)
    if args.require_complete and pending:
        parser.exit(1, f"Còn {pending} nguồn chưa xử lý.\n")
    if args.examples:
        by_src = {}
        for row in rows:
            by_src.setdefault(row["src_id"], {})[row["kieu"]] = row["text"]
        for src in random.Random(42).sample(sorted(by_src), min(10, len(by_src))):
            print(f"\n**`{src}`**")
            for name, text in [("Gốc", source[src]["text"]), ("A", by_src[src]["A"]), ("B", by_src[src]["B"])]:
                print(f"- **{name}** — {' '.join(text.split())}")
    if args.next_sources:
        done = {row["src_id"] for row in rows} | set(skipped)
        remaining = sorted((src for src in source if src not in done), key=lambda src: priority(source[src]))
        for src in remaining[:args.next_sources]:
            positives = ", ".join(label for label in LABELS if source[src][label] == "1")
            print(f"\n{src} | fold={folds[src]} | {positives}\n{source[src]['text']}")
    print("\nKiểm tra cấu trúc và dữ liệu: đạt.")


if __name__ == "__main__":
    main()
