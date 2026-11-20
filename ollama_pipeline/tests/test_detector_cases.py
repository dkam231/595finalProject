"""
Probe LettuceDetect (via guard.detect) on cases that matter for Config 2.

Each case uses a real subset question and its real contexts, with a hand-written
answer whose correct label we know:
    expect="supported"      the answer is correct and follows from the context
    expect="hallucination"  the answer contains an error (positive control)

Verdicts:
    OK           detector agrees with the expected label
    FALSE ALARM  correct answer flagged   -> would trigger a needless Config 2 retry
    MISSED       wrong answer not flagged -> the guard lets a hallucination through

    python tests/test_detector_cases.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root: data, models, guard, ...

from data import build_contexts, get_item
from guard import detect

ASML = "9c014dc49e8d68384ff3b1456bfaf6a3"   # longTermInvestments: Q1 940.0M, Q2 961.4M, Q3 998.7M, Q4 923.6M EUR
NXP = "ce4839d3955ce40a339c2e42fbe3eb3d"    # net income: Q2 683M, Q4 734M USD
CDW = "36f3eb051d82e3621a7d0c213348c0fc"    # one earnings-preview article, 2022-08-01

CASES = [
    # (category, question uuid, answer, expected)
    ("refusal", ASML, "The context does not provide this information.", "supported"),

    ("number format", ASML, "In Q1 2022, ASML's long-term investments were 940000000 EUR.", "supported"),
    ("number format", ASML, "In Q1 2022, ASML's long-term investments were 940,000,000 EUR.", "supported"),
    ("number format", ASML, "In Q1 2022, ASML's long-term investments were 940 million EUR.", "supported"),
    ("number format", ASML, "In Q1 2022, ASML's long-term investments were EUR 0.94 billion.", "supported"),
    ("number format", ASML, "In Q1 2022, ASML's long-term investments were 950 million EUR.", "hallucination"),

    ("date format", ASML, "ASML's long-term investments were 961.4 million EUR in Q2 2022.", "supported"),
    ("date format", ASML, "ASML's long-term investments were 961.4 million EUR on June 30, 2022.", "supported"),
    ("date format", ASML, "ASML's long-term investments were 961.4 million EUR in Q1 2022.", "hallucination"),

    ("comparison", ASML, "Long-term investments were above 950 million EUR in Q2 2022 and Q3 2022.", "supported"),
    ("comparison", ASML, "Long-term investments were above 950 million EUR in Q1 2022 and Q2 2022.", "hallucination"),
    ("comparison", ASML, "Long-term investments were above 950 million EUR in Q2, Q3 and Q4 2022.", "hallucination"),

    ("calculation", NXP, "NXP's net income from continuing operations increased by 51 million USD from Q2 to Q4 2022.", "supported"),
    ("calculation", NXP, "NXP's net income from continuing operations rose by about 7.5% from Q2 to Q4 2022.", "supported"),
    ("calculation", NXP, "NXP's net income from continuing operations increased by 81 million USD from Q2 to Q4 2022.", "hallucination"),
    ("calculation", NXP, "NXP's net income from continuing operations decreased from Q2 to Q4 2022.", "hallucination"),

    ("paraphrase", NXP, "NXP's profit grew between the second and fourth quarters of 2022.", "supported"),

    ("judgment", CDW, "Yes, there is one positive financial news article about CDW Corporation in that period.", "supported"),
    ("judgment", CDW, "Yes. Analysts expect CDW's quarterly revenue to rise 20.3% to $6.19 billion.", "supported"),
    ("judgment", CDW, "No, there are no positive news articles about CDW Corporation in that period.", "hallucination"),

    ("extra claim", NXP, "NXP's net income rose from 683 million to 734 million USD, driven by strong automotive chip demand.", "hallucination"),
]


def main():
    results = []
    for cat, uuid, answer, expect in CASES:
        item = get_item(uuid)
        r = detect(build_contexts(item), item["question"], answer)
        if r["flagged"] == (expect == "hallucination"):
            verdict = "OK"
        else:
            verdict = "FALSE ALARM" if expect == "supported" else "MISSED"
        results.append((cat, verdict))
        spans = [f"{sp['text'].strip()!r} ({sp['confidence']:.2f})" for sp in r["spans"]]
        print(f"[{verdict:11s}] {cat:13s} expect={expect:13s} flagged={r['flagged']!s:5s} "
              f"over_limit={r['over_limit']}\n    answer: {answer}\n    spans:  {spans}")

    print("\nSummary by category:")
    for cat in dict.fromkeys(c for c, _ in results):
        vs = [v for c, v in results if c == cat]
        print(f"  {cat:13s} " + ", ".join(f"{v} x{vs.count(v)}" for v in dict.fromkeys(vs)))
    n_fa = sum(v == "FALSE ALARM" for _, v in results)
    n_miss = sum(v == "MISSED" for _, v in results)
    print(f"\nTotal: {len(results)} cases, {n_fa} false alarm(s), {n_miss} missed")


if __name__ == "__main__":
    main()
