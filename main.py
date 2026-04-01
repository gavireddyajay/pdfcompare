"""
PDF Text Comparator using BAAI/bge-large-en-v1.5
High-accuracy semantic comparison of two PDFs with different layouts.

Install dependencies:
    pip install pymupdf sentence-transformers scikit-learn numpy torch
"""

import re
import numpy as np
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ── Model ─────────────────────────────────────────────────────────────────────
# BGE models require this instruction prefix for query/doc embeddings
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
MODEL_NAME = "BAAI/bge-large-en-v1.5"

# ── Text Extraction ───────────────────────────────────────────────────────────

def extract_text(path: str) -> str:
    """Extract and clean all text from a PDF."""
    doc = fitz.open(path)
    pages = [page.get_text("text") for page in doc]
    raw = "\n".join(pages)
    text = re.sub(r"\s+", " ", raw).strip()
    return text


def extract_pages(path: str) -> list[str]:
    """Return cleaned text per page."""
    doc = fitz.open(path)
    return [re.sub(r"\s+", " ", p.get_text("text")).strip() for p in doc]


def split_sentences(text: str, min_len: int = 25) -> list[str]:
    """Split text into meaningful sentences."""
    sents = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sents if len(s.strip()) >= min_len]


def chunk_text(text: str, chunk_size: int = 150) -> list[str]:
    """Split text into word-based chunks."""
    words = text.split()
    return [
        " ".join(words[i:i + chunk_size])
        for i in range(0, len(words), chunk_size)
    ]


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed(model: SentenceTransformer, texts: list[str], use_instruction: bool = False) -> np.ndarray:
    """
    Encode texts with optional BGE instruction prefix.
    BGE works best WITH the instruction prefix for retrieval/comparison tasks.
    """
    if use_instruction:
        texts = [BGE_INSTRUCTION + t for t in texts]
    return model.encode(
        texts,
        normalize_embeddings=True,   # BGE recommendation
        show_progress_bar=False,
        batch_size=32
    )


# ── Comparison Functions ──────────────────────────────────────────────────────

def full_doc_similarity(model, text1: str, text2: str) -> float:
    """Embed full documents (truncated) and return cosine similarity %."""
    t1 = " ".join(text1.split()[:512])
    t2 = " ".join(text2.split()[:512])
    embs = embed(model, [t1, t2], use_instruction=True)
    score = cosine_similarity([embs[0]], [embs[1]])[0][0]
    return round(float(score) * 100, 2)


def chunk_level_comparison(model, text1: str, text2: str, chunk_size: int = 150) -> dict:
    """
    Break both docs into chunks, embed, and find best semantic match per chunk.
    Detects missing or reordered sections.
    """
    chunks1 = chunk_text(text1, chunk_size)
    chunks2 = chunk_text(text2, chunk_size)

    embs1 = embed(model, chunks1, use_instruction=True)
    embs2 = embed(model, chunks2, use_instruction=True)

    sim_matrix = cosine_similarity(embs1, embs2)  # shape: (n1, n2)

    results = []
    for i, chunk in enumerate(chunks1):
        best_score = float(sim_matrix[i].max())
        best_j     = int(sim_matrix[i].argmax())
        results.append({
            "chunk_id":   i + 1,
            "pdf1_text":  chunk[:100] + ("..." if len(chunk) > 100 else ""),
            "best_match": chunks2[best_j][:100] + ("..." if len(chunks2[best_j]) > 100 else ""),
            "score":      round(best_score * 100, 1),
        })

    avg_sim    = round(float(sim_matrix.max(axis=1).mean()) * 100, 2)
    low_match  = [r for r in results if r["score"] < 70]
    high_match = [r for r in results if r["score"] >= 90]

    return {
        "avg_similarity":    avg_sim,
        "total_chunks":      len(chunks1),
        "high_match_count":  len(high_match),
        "low_match_chunks":  low_match,
        "all_chunks":        results,
    }


def find_missing_sentences(model, text1: str, text2: str, threshold: float = 0.78) -> list[dict]:
    """
    Find sentences in PDF1 that have no close semantic match in PDF2.
    threshold=0.78 is well-calibrated for BGE-large.
    """
    sents1 = split_sentences(text1)
    sents2 = split_sentences(text2)

    if not sents1 or not sents2:
        return []

    embs1 = embed(model, sents1, use_instruction=True)
    embs2 = embed(model, sents2, use_instruction=True)

    sim_matrix = cosine_similarity(embs1, embs2)

    missing = []
    for i, row in enumerate(sim_matrix):
        best_score = float(row.max())
        if best_score < threshold:
            missing.append({
                "sentence": sents1[i],
                "best_score": round(best_score * 100, 1),
            })
    return missing


def page_level_comparison(model, pdf1_path: str, pdf2_path: str) -> list[dict]:
    """
    Compare page-by-page (useful when page count matches).
    """
    pages1 = extract_pages(pdf1_path)
    pages2 = extract_pages(pdf2_path)

    # Pad shorter list
    max_len = max(len(pages1), len(pages2))
    pages1 += [""] * (max_len - len(pages1))
    pages2 += [""] * (max_len - len(pages2))

    results = []
    for i, (p1, p2) in enumerate(zip(pages1, pages2)):
        if not p1.strip() or not p2.strip():
            results.append({"page": i + 1, "score": 0.0, "note": "Empty page"})
            continue
        embs = embed(model, [p1[:512], p2[:512]], use_instruction=True)
        score = float(cosine_similarity([embs[0]], [embs[1]])[0][0]) * 100
        results.append({"page": i + 1, "score": round(score, 1)})

    return results


# ── Report Printer ────────────────────────────────────────────────────────────

def print_report(
    pdf1_path, pdf2_path,
    doc_sim, chunk_res, missing, page_res
):
    SEP = "=" * 65

    print(f"\n{SEP}")
    print(f"  PDF COMPARISON REPORT — BAAI/bge-large-en-v1.5")
    print(SEP)
    print(f"  PDF 1 : {pdf1_path}")
    print(f"  PDF 2 : {pdf2_path}")
    print(SEP)

    # Overall scores
    print("\n📊  SIMILARITY SCORES")
    scores = {
        "Full Document":    doc_sim,
        "Chunk Average":    chunk_res["avg_similarity"],
    }
    for label, val in scores.items():
        filled = int(val / 5)
        bar = "█" * filled + "░" * (20 - filled)
        print(f"  {label:<18} {bar}  {val}%")

    # Chunk summary
    print(f"\n📦  CHUNK ANALYSIS  ({chunk_res['total_chunks']} chunks from PDF1)")
    print(f"  ✅ High match (≥90%) : {chunk_res['high_match_count']} chunks")
    print(f"  ⚠  Low match (<70%)  : {len(chunk_res['low_match_chunks'])} chunks")

    if chunk_res["low_match_chunks"]:
        print("\n  Low-match chunks detail:")
        for c in chunk_res["low_match_chunks"][:5]:
            print(f"\n  [Chunk {c['chunk_id']}] Score: {c['score']}%")
            print(f"  PDF1 : {c['pdf1_text']}")
            print(f"  PDF2 : {c['best_match']}")

    # Missing sentences
    print(f"\n🔍  MISSING SENTENCES  (in PDF1, no close match in PDF2)")
    print(f"  Count : {len(missing)}")
    if missing:
        for i, m in enumerate(missing[:5], 1):
            print(f"\n  {i}. [Best score: {m['best_score']}%]")
            print(f"     {m['sentence'][:140]}")

    # Page-level
    if page_res:
        print(f"\n📄  PAGE-LEVEL SIMILARITY")
        for p in page_res:
            note = p.get("note", "")
            bar  = "█" * int(p["score"] / 5) + "░" * (20 - int(p["score"] / 5))
            print(f"  Page {p['page']:>3}  {bar}  {p['score']}%  {note}")

    # Verdict
    avg = chunk_res["avg_similarity"]
    print(f"\n{'─'*65}")
    print("  ✅  VERDICT")
    if avg >= 92:
        verdict = "Documents are semantically IDENTICAL in content."
    elif avg >= 78:
        verdict = "Documents are MOSTLY equivalent — minor content gaps."
    elif avg >= 60:
        verdict = "Documents PARTIALLY match — notable content differences."
    else:
        verdict = "Documents are SIGNIFICANTLY different in content."
    print(f"  {verdict}")
    print(SEP + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def compare_pdfs(pdf1_path: str, pdf2_path: str):
    print(f"\n⏳ Loading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    print("📖 Extracting text from PDFs...")
    text1 = extract_text(pdf1_path)
    text2 = extract_text(pdf2_path)

    w1, w2 = len(text1.split()), len(text2.split())
    print(f"   PDF1: {w1} words  |  PDF2: {w2} words")

    print("🔄 Running comparisons...")
    doc_sim   = full_doc_similarity(model, text1, text2)
    chunk_res = chunk_level_comparison(model, text1, text2)
    missing   = find_missing_sentences(model, text1, text2)
    page_res  = page_level_comparison(model, pdf1_path, pdf2_path)

    print_report(pdf1_path, pdf2_path, doc_sim, chunk_res, missing, page_res)


if __name__ == "__main__":
    compare_pdfs("/home/ajay/Downloads/projects/PACKX/sample1_Input.pdf", "/home/ajay/Downloads/projects/PACKX/sample1_Output.pdf")
