"""Live demo: paste an Arabic article and an LLM summary, see every sentence colored by the checker.

Run from the repository root:
    python demo/app.py --model models/arabert_full
Then open the local link printed in the terminal (add --share for a public link).
"""
import argparse
import html
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.checker import STRATEGIES, Checker  # noqa: E402

COLORS = {"supported": "#d4edda", "contradicted": "#f8d7da", "unverifiable": "#fff3cd"}
STRATEGY_NAMES = {"windows": "All windows (best)", "concat": "Top-3 sentences",
                  "best_sentence": "Best single sentence", "full": "Whole article (512 tokens)"}

EXAMPLE_SOURCE = """افتتحت بلدية طرابلس يوم الاثنين حديقة عامة جديدة على مساحة خمسة آلاف متر مربع في منطقة الميناء.
وقال رئيس البلدية إن الحديقة تضم ملعبا للأطفال ومسارا للمشي ومكتبة صغيرة مفتوحة للجميع.
وأضاف أن المشروع نُفذ بتمويل من منحة أوروبية، وأن العمل فيه استمر ثمانية أشهر.
ومن المتوقع أن تستقبل الحديقة آلاف الزوار في عطلة نهاية الأسبوع."""
EXAMPLE_SUMMARY = """افتتحت بلدية طرابلس حديقة عامة جديدة في منطقة الميناء.
تضم الحديقة ملعبا للأطفال ومسارا للمشي ومكتبة صغيرة.
استمر العمل في المشروع سنتين كاملتين.
بلغت كلفة المشروع ثلاثة ملايين دولار."""


def build(checker: Checker):
    def run(source, summary, strategy_name):
        strategy = {v: k for k, v in STRATEGY_NAMES.items()}[strategy_name]
        res = checker.check(source, summary, strategy)
        if res.empty:
            return "<p>Please enter both texts.</p>", None
        spans = "".join(
            f'<span title="{r.label} ({r.confidence:.0%})&#10;evidence: {html.escape(r.evidence[:300])}" '
            f'style="background:{COLORS[r.label]};padding:3px 5px;border-radius:5px;margin:2px;color:#222">'
            f'{html.escape(r.statement)}</span> ' for r in res.itertuples())
        legend = " ".join(f'<span style="background:{c};padding:2px 8px;border-radius:4px;color:#222">{l}</span>'
                          for l, c in COLORS.items())
        rate = (res.label != "supported").mean()
        out = (f'<div dir="rtl" style="font-size:18px;line-height:2.2">{spans}</div>'
               f'<p style="margin-top:12px">{legend} &nbsp;|&nbsp; <b>{rate:.0%}</b> of sentences not supported '
               f'&nbsp;|&nbsp; hover a sentence to see its evidence</p>')
        table = res[["statement", "label", "confidence", "evidence"]].rename(columns={
            "statement": "sentence", "label": "label", "confidence": "confidence", "evidence": "evidence used"})
        return out, table

    with gr.Blocks(title="Arabic hallucination checker") as demo:
        gr.Markdown("## Arabic hallucination checker\nCMPS 364 Project 5: AraBERT fine-tuned on ARAFA, "
                    "labels each summary sentence as **supported**, **contradicted** or **unverifiable**.")
        with gr.Row():
            src = gr.Textbox(label="Source article", lines=12, rtl=True, value=EXAMPLE_SOURCE)
            summ = gr.Textbox(label="LLM summary", lines=12, rtl=True, value=EXAMPLE_SUMMARY)
        strat = gr.Radio(list(STRATEGY_NAMES.values()), value=STRATEGY_NAMES["windows"], label="Evidence strategy")
        btn = gr.Button("Check", variant="primary")
        out_html = gr.HTML()
        out_table = gr.Dataframe(wrap=True)
        btn.click(run, [src, summ, strat], [out_html, out_table])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/arabert_full")
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    a = ap.parse_args()
    build(Checker(a.model)).launch(share=a.share)
