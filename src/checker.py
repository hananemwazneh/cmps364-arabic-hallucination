"""Arabic faithfulness checker.

Labels every sentence of an LLM output as supported / contradicted / unverifiable
against a source text, using an AraBERT model fine-tuned on ARAFA (notebook 02).

Library use:
    from src.checker import Checker
    checker = Checker("models/arabert_full")
    df = checker.check(source_text, summary_text, strategy="windows")

Command line:
    python src/checker.py --model models/arabert_full --source article.txt --summary summary.txt
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["SUPPORTED", "REFUTED", "NEI"]
NAMES = {"SUPPORTED": "supported", "REFUTED": "contradicted", "NEI": "unverifiable"}
STRATEGIES = ["full", "concat", "best_sentence", "windows"]

_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")


def normalize_ar(text: str) -> str:
    """Light Arabic normalization, identical to the one used for training (notebook 01)."""
    t = _DIACRITICS.sub("", str(text)).replace("ـ", "")
    t = re.sub("[إأآ]", "ا", t).replace("ى", "ي")
    return re.sub(r"\s+", " ", t).strip()


def split_sentences(text: str, min_words: int = 3) -> list[str]:
    """Split on . ! ? ؟ followed by a space, and on line breaks; drop bullets and short fragments."""
    parts = re.split(r"(?<=[.!?؟])\s+|\n+", str(text).replace("\r", "\n"))
    out = []
    for p in parts:
        p = re.sub(r"^\s*([-•*·]|\d+[.)-])\s*", "", p).strip()
        if len(p.split()) >= min_words:
            out.append(p)
    return out


class Checker:
    def __init__(self, model_dir: str | Path, temperature: float | None = None,
                 embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 top_k: int = 3, window: int = 3, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.T = temperature if temperature is not None else self._read_temperature(model_dir)
        self.top_k, self.window = top_k, window
        self.emb = None
        try:  # multilingual sentence embeddings for retrieval; TF-IDF fallback if unavailable
            from sentence_transformers import SentenceTransformer
            self.emb = SentenceTransformer(embedding_model, device=self.device)
        except Exception as e:  # noqa: BLE001
            print(f"[checker] embedding model unavailable ({type(e).__name__}); using TF-IDF retrieval")

    @staticmethod
    def _read_temperature(model_dir) -> float:
        name = Path(model_dir).name
        f = Path("results") / f"calibration_{name}.csv"
        return float(pd.read_csv(f)["T"].iloc[-1]) if f.exists() else 1.2  # 1.2 = value fitted for arabert_full

    # ---------- building blocks ----------
    @torch.no_grad()
    def nli(self, claims: list[str], evidences: list[str], max_len: int = 256, bs: int = 32) -> np.ndarray:
        """Calibrated probabilities [supported, refuted, NEI] for (claim, evidence) pairs."""
        out = []
        for i in range(0, len(claims), bs):
            enc = self.tok([normalize_ar(c) for c in claims[i:i + bs]], [normalize_ar(e) for e in evidences[i:i + bs]],
                           truncation="longest_first", max_length=max_len, padding=True,
                           return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**enc).logits.float() / self.T, -1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))

    def retrieve(self, statements: list[str], source_sents: list[str]) -> list[list[int]]:
        """Indices of the top-k most similar source sentences for each statement, in source order."""
        if self.emb is not None:
            S = self.emb.encode([normalize_ar(s) for s in source_sents], normalize_embeddings=True)
            Q = self.emb.encode([normalize_ar(s) for s in statements], normalize_embeddings=True)
            sims = Q @ S.T
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([normalize_ar(s) for s in source_sents])
            sims = (v.transform([normalize_ar(s) for s in statements]) @ v.transform([normalize_ar(s) for s in source_sents]).T).toarray()
        return [sorted(t.tolist()) for t in np.argsort(-sims, axis=1)[:, :self.top_k]]

    # ---------- main entry point ----------
    def check(self, source: str, output: str, strategy: str = "windows") -> pd.DataFrame:
        """One row per statement of `output`: label, confidence, class probabilities and evidence."""
        assert strategy in STRATEGIES, f"strategy must be one of {STRATEGIES}"
        stmts, src = split_sentences(output), split_sentences(source, min_words=2)
        if not stmts or not src:
            return pd.DataFrame()

        if strategy == "full":
            P, evid = self.nli(stmts, [source] * len(stmts), max_len=512), ["(whole source)"] * len(stmts)
            pred = P.argmax(1)
        elif strategy in ("concat", "best_sentence"):
            top = self.retrieve(stmts, src)
            if strategy == "concat":
                evid = [" ".join(src[j] for j in t) for t in top]
                P = self.nli(stmts, evid)
            else:
                pairs = [(i, j) for i, t in enumerate(top) for j in t]
                Pp = self.nli([stmts[i] for i, _ in pairs], [src[j] for _, j in pairs])
                P, evid, best = np.zeros((len(stmts), 3)), [""] * len(stmts), np.full(len(stmts), -1.0)
                for (i, j), p in zip(pairs, Pp):
                    if max(p[0], p[1]) > best[i]:  # keep the most decisive sentence
                        best[i], P[i], evid[i] = max(p[0], p[1]), p, src[j]
            pred = P.argmax(1)
        else:  # windows: no retrieval, check every window of consecutive source sentences
            wins = [" ".join(src[i:i + self.window]) for i in range(max(1, len(src) - self.window + 1))]
            Pp = self.nli([s for s in stmts for _ in wins], [w for _ in stmts for w in wins]).reshape(len(stmts), len(wins), 3)
            P, evid, pred = np.zeros((len(stmts), 3)), [""] * len(stmts), np.zeros(len(stmts), dtype=int)
            for i in range(len(stmts)):
                js, jr = Pp[i, :, 0].argmax(), Pp[i, :, 1].argmax()
                s_max, r_max = Pp[i, js, 0], Pp[i, jr, 1]
                if s_max >= 0.5:      # some window supports it
                    pred[i], P[i], evid[i] = 0, Pp[i, js], wins[js]
                elif r_max >= 0.5:    # no support, but some window contradicts it
                    pred[i], P[i], evid[i] = 1, Pp[i, jr], wins[jr]
                else:                 # nothing supports or contradicts it
                    nei = 1 - max(s_max, r_max)
                    pred[i], P[i], evid[i] = 2, np.array([s_max, r_max, nei]) / (s_max + r_max + nei), wins[js]

        return pd.DataFrame({
            "sent_id": range(len(stmts)), "statement": stmts,
            "label": [NAMES[LABELS[p]] for p in pred],
            "confidence": P[np.arange(len(pred)), pred].round(3),
            "p_supported": P[:, 0].round(3), "p_contradicted": P[:, 1].round(3), "p_unverifiable": P[:, 2].round(3),
            "evidence": evid})


def main():
    ap = argparse.ArgumentParser(description="Check an Arabic LLM output against its source.")
    ap.add_argument("--model", default="models/arabert_full", help="folder of the fine-tuned model")
    ap.add_argument("--source", required=True, help="text file with the source article")
    ap.add_argument("--summary", required=True, help="text file with the LLM output")
    ap.add_argument("--strategy", default="windows", choices=STRATEGIES)
    ap.add_argument("--out", help="optional CSV file for the results")
    a = ap.parse_args()
    res = Checker(a.model).check(Path(a.source).read_text(encoding="utf-8"),
                                 Path(a.summary).read_text(encoding="utf-8"), a.strategy)
    pd.set_option("display.max_colwidth", 80)
    print(res[["statement", "label", "confidence"]].to_string())
    print(f"\nhallucination rate: {(res.label != 'supported').mean():.0%} of statements not supported")
    if a.out:
        res.to_csv(a.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
