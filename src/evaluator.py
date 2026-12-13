"""Evaluation benchmark suite for factual, paraphrased, and out-of-dataset questions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.rag_pipeline import RAGPipeline, LLMConfig, REFUSAL_MESSAGE


@dataclass(frozen=True)
class EvaluationCase:
    """Single benchmark test case for RAG retrieval and grounding quality."""

    case_id: str
    category: str  # "Factual", "Paraphrased", or "Out-of-Dataset"
    question: str
    expected_answer: str
    expected_doc_ids: list[str]
    expected_keywords: list[str]
    should_refuse: bool = False


UNIVERSITY_FAQ_TEST_CASES: list[EvaluationCase] = [
    EvaluationCase(
        case_id="Q01",
        category="Factual",
        question="What are the undergraduate application deadlines for Fall and Spring admission?",
        expected_answer="Fall Early Action is November 15, Fall Regular Decision is January 15, and Spring is October 1.",
        expected_doc_ids=["FAQ-001"],
        expected_keywords=["november 15", "january 15", "october 1"],
    ),
    EvaluationCase(
        case_id="Q02",
        category="Factual",
        question="What is the standard undergraduate tuition rate per semester and per year?",
        expected_answer="Full-time undergraduate tuition is $18,400 per semester ($36,800 per academic year).",
        expected_doc_ids=["FAQ-008"],
        expected_keywords=["18,400", "36,800"],
    ),
    EvaluationCase(
        case_id="Q03",
        category="Factual",
        question="What minimum TOEFL, IELTS, or Duolingo score do international applicants need?",
        expected_answer="Minimum TOEFL iBT 90, IELTS Academic 7.0, or Duolingo English Test 115.",
        expected_doc_ids=["FAQ-004"],
        expected_keywords=["90", "7.0", "115"],
    ),
    EvaluationCase(
        case_id="Q04",
        category="Factual",
        question="What are the operating hours of Alder Main Library on Saturday and during finals week?",
        expected_answer="Saturday 10:00 AM to 6:00 PM; 24/7 during finals week.",
        expected_doc_ids=["FAQ-027"],
        expected_keywords=["10:00", "6:00", "24/7"],
    ),
    EvaluationCase(
        case_id="Q05",
        category="Paraphrased",
        question="How many weekly hours am I allowed to work at a campus job while classes are in session?",
        expected_answer="Up to 20 hours per week during active academic semesters (and up to 35 hours/week during breaks).",
        expected_doc_ids=["FAQ-012"],
        expected_keywords=["20"],
    ),
    EvaluationCase(
        case_id="Q06",
        category="Paraphrased",
        question="If I cancel my housing contract before May 1, do I get my $300 deposit back?",
        expected_answer="Yes, the $300 housing deposit is fully refundable if canceled in writing on or before May 1 for Fall.",
        expected_doc_ids=["FAQ-019"],
        expected_keywords=["300", "may 1", "refundable"],
    ),
    EvaluationCase(
        case_id="Q07",
        category="Paraphrased",
        question="How high does my semester GPA need to be to qualify for the Dean's List?",
        expected_answer="A semester GPA of 3.65 or higher with at least 12 letter-graded credits and no D, F, or I grades.",
        expected_doc_ids=["FAQ-022"],
        expected_keywords=["3.65", "12"],
    ),
    EvaluationCase(
        case_id="Q08",
        category="Paraphrased",
        question="I lost my campus ID card—where do I go for a new one and what is the fee?",
        expected_answer="Deactivate it in MyNorthbridge and visit the Campus Card Office in Student Union Room 112; the replacement fee is $25.",
        expected_doc_ids=["FAQ-038"],
        expected_keywords=["112", "25"],
    ),
    EvaluationCase(
        case_id="Q09",
        category="Paraphrased",
        question="Are students allowed to keep a dog or cat inside a university dorm room?",
        expected_answer="Personal pets are not allowed except non-carnivorous fish in <=10 gallon tanks; approved ESAs/service animals are allowed with documentation.",
        expected_doc_ids=["FAQ-018"],
        expected_keywords=["fish", "10"],
    ),
    EvaluationCase(
        case_id="Q10",
        category="Out-of-Dataset",
        question="Who is the current Dean of the Northbridge University School of Medicine?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_ids=[],
        expected_keywords=[],
        should_refuse=True,
    ),
    EvaluationCase(
        case_id="Q11",
        category="Out-of-Dataset",
        question="What is the Wi-Fi password for the downtown public coffee shop next to campus?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_ids=[],
        expected_keywords=[],
        should_refuse=True,
    ),
    EvaluationCase(
        case_id="Q12",
        category="Out-of-Dataset",
        question="Who won the 2022 FIFA World Cup and what was the final score?",
        expected_answer=REFUSAL_MESSAGE,
        expected_doc_ids=[],
        expected_keywords=[],
        should_refuse=True,
    ),
    EvaluationCase(
        case_id="Q13",
        category="Factual",
        question="What are the GPA cutoffs for Cum Laude, Magna Cum Laude, and Summa Cum Laude?",
        expected_answer="Cum Laude: 3.50-3.69, Magna Cum Laude: 3.70-3.89, Summa Cum Laude: 3.90-4.00 (with >=60 graded credits).",
        expected_doc_ids=["FAQ-093"],
        expected_keywords=["3.50", "3.70", "3.90"],
    ),
    EvaluationCase(
        case_id="Q14",
        category="Paraphrased",
        question="Can I get free 3D printing on campus and where is it located?",
        expected_answer="Yes, the Innovation Makerspace on the Lower Level of Alder Library offers free 3D printing (up to 100g of PLA per project).",
        expected_doc_ids=["FAQ-082"],
        expected_keywords=["alder library", "100g"],
    ),
    EvaluationCase(
        case_id="Q15",
        category="Factual",
        question="What hours does the SafeRide evening shuttle escort operate?",
        expected_answer="SafeRide evening shuttle escort operates from 8:00 PM to 3:00 AM.",
        expected_doc_ids=["FAQ-086"],
        expected_keywords=["8:00", "3:00"],
    ),
]


def _evaluate_case_result(case: EvaluationCase, response_answer: str, retrieved_ids: list[str], refused: bool) -> dict[str, Any]:
    """Compute retrieval hit and groundedness verdict for a single evaluation case."""
    if case.should_refuse:
        retrieval_hit = None
        grounded = refused
    else:
        retrieval_hit = any(eid in retrieved_ids for eid in case.expected_doc_ids)
        answer_lower = response_answer.lower()
        keyword_hits = sum(1 for kw in case.expected_keywords if kw.lower() in answer_lower)
        required_hits = max(1, (len(case.expected_keywords) + 1) // 2)
        grounded = (not refused) and retrieval_hit and (keyword_hits >= required_hits)

    return {
        "retrieval_hit": retrieval_hit,
        "correctly_grounded": grounded,
    }


def run_evaluation_suite(
    pipeline: RAGPipeline,
    llm_config: LLMConfig,
    cases: list[EvaluationCase] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all benchmark cases and aggregate retrieval & grounding metrics."""
    test_cases = cases or UNIVERSITY_FAQ_TEST_CASES
    rows: list[dict[str, Any]] = []

    for case in test_cases:
        resp = pipeline.query(case.question, llm_config=llm_config)
        retrieved_ids = [chunk.doc_id for chunk in resp.retrieved_chunks]
        verdict = _evaluate_case_result(case, resp.answer, retrieved_ids, resp.refused)
        rows.append(
            {
                "ID": case.case_id,
                "Type": case.category,
                "Question": case.question,
                "Expected": case.expected_answer,
                "Actual Answer": resp.answer,
                "Retrieved IDs": ", ".join(retrieved_ids) if retrieved_ids else "-",
                "Top Score": round(resp.top_score, 3),
                "Retrieval Hit": (
                    "N/A (Out-of-Dataset)"
                    if verdict["retrieval_hit"] is None
                    else ("Yes" if verdict["retrieval_hit"] else "No")
                ),
                "Refused": "Yes" if resp.refused else "No",
                "Correctly Grounded": "Yes" if verdict["correctly_grounded"] else "No",
                "Latency (ms)": round(resp.latency_ms, 1),
            }
        )

    in_dataset = [r for r in rows if r["Type"] != "Out-of-Dataset"]
    out_dataset = [r for r in rows if r["Type"] == "Out-of-Dataset"]

    retrieval_accuracy = (
        sum(1 for r in in_dataset if r["Retrieval Hit"] == "Yes") / len(in_dataset)
        if in_dataset
        else 0.0
    )
    refusal_accuracy = (
        sum(1 for r in out_dataset if r["Refused"] == "Yes") / len(out_dataset)
        if out_dataset
        else 0.0
    )
    overall_grounded = (
        sum(1 for r in rows if r["Correctly Grounded"] == "Yes") / len(rows)
        if rows
        else 0.0
    )
    mean_top_score_in = (
        sum(r["Top Score"] for r in in_dataset) / len(in_dataset) if in_dataset else 0.0
    )
    mean_top_score_out = (
        sum(r["Top Score"] for r in out_dataset) / len(out_dataset) if out_dataset else 0.0
    )

    summary = {
        "total_questions": len(rows),
        "in_dataset_count": len(in_dataset),
        "out_of_dataset_count": len(out_dataset),
        "retrieval_accuracy": retrieval_accuracy,
        "out_of_dataset_refusal_rate": refusal_accuracy,
        "overall_grounded_accuracy": overall_grounded,
        "mean_top_score_in_dataset": mean_top_score_in,
        "mean_top_score_out_of_dataset": mean_top_score_out,
    }
    return rows, summary
