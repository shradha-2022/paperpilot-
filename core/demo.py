"""
Offline Demo Mode loader for PaperPilot.
Pre-loads realistic RAG research papers, vector chunks, multi-agent reviews,
comparison table, mind map, quiz, and flashcards for reliable offline demos.
"""

from typing import Any
import numpy as np
import pandas as pd

from core.ingest import get_chroma_collection, get_embedding_model
from sources.base import PaperRecord


def get_demo_papers() -> list[PaperRecord]:
    """Return 3 realistic open-access RAG papers with shared references for graphs & charts."""
    return [
        PaperRecord(
            paper_id="arxiv:2005.11401",
            title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            authors=["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus", "Fabio Petroni"],
            year=2020,
            abstract=(
                "Large pre-trained language models store factual knowledge in parameters but "
                "struggle to access and manipulate knowledge precisely. We explore RAG models "
                "combining parametric seq2seq memory with a non-parametric dense Wikipedia index."
            ),
            citation_count=4850,
            sources=["arXiv", "OpenAlex", "Semantic Scholar"],
            arxiv_id="2005.11401",
            doi="10.48550/arXiv.2005.11401",
            url="https://arxiv.org/abs/2005.11401",
            pdf_url="https://arxiv.org/pdf/2005.11401.pdf",
            is_open_access=True,
            oa_source="arXiv",
            venue="NeurIPS 2020",
            referenced_works=["https://openalex.org/W_DPR_2020", "https://openalex.org/W_BART_2019"],
        ),
        PaperRecord(
            paper_id="arxiv:2408.10343",
            title="LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain",
            authors=["Nicholas Pipitone", "Ghita Houir Alami"],
            year=2024,
            abstract=(
                "We introduce LegalBench-RAG, a retrieval-focused benchmark of 6,889 query-answer "
                "pairs across 79.7M characters of legal contracts, measuring exact minimal snippet retrieval."
            ),
            citation_count=145,
            sources=["arXiv", "OpenAlex"],
            arxiv_id="2408.10343",
            url="https://arxiv.org/abs/2408.10343",
            pdf_url="https://arxiv.org/pdf/2408.10343.pdf",
            is_open_access=True,
            oa_source="arXiv",
            venue="arXiv Preprint",
            referenced_works=["https://openalex.org/W_DPR_2020", "https://openalex.org/W_LEGALBENCH_2023"],
        ),
        PaperRecord(
            paper_id="arxiv:2401.15884",
            title="Corrective Retrieval Augmented Generation",
            authors=["Shi-Qi Yan", "Jia-Chen Gu", "Yun Zhu", "Zhen-Hua Ling"],
            year=2024,
            abstract=(
                "Standard RAG relies heavily on the relevance of retrieved documents. We propose CRAG, "
                "a lightweight retrieval evaluator that triggers web search or knowledge refinement when retrieval quality is low."
            ),
            citation_count=812,
            sources=["arXiv", "OpenAlex"],
            arxiv_id="2401.15884",
            url="https://arxiv.org/abs/2401.15884",
            pdf_url="https://arxiv.org/pdf/2401.15884.pdf",
            is_open_access=True,
            oa_source="arXiv",
            venue="arXiv Preprint",
            referenced_works=["https://openalex.org/W_DPR_2020", "https://openalex.org/W_RAG_2020"],
        ),
    ]


def _demo_chunks_payload() -> list[dict[str, Any]]:
    return [
        {
            "id": "arxiv:2005.11401::chunk_0",
            "text": (
                "Retrieval-Augmented Generation (RAG) combines a pre-trained seq2seq generator (BART-large) "
                "with a Dense Passage Retriever (DPR) over Wikipedia. Unlike closed-book models, RAG updates "
                "factual knowledge simply by swapping the non-parametric document index without retraining."
            ),
            "meta": {
                "paper_id": "arxiv:2005.11401",
                "paper_title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "short_label": "Lewis et al., 2020",
                "page": 1,
                "page_end": 1,
                "section": "Abstract",
                "source_type": "full_pdf",
                "is_ephemeral": False,
                "chunk_index": 0,
            },
        },
        {
            "id": "arxiv:2005.11401::chunk_1",
            "text": (
                "RAG sets state-of-the-art results on Natural Questions (44.5 EM), TriviaQA, and WebQuestions, "
                "and generates more specific, factual text than pure BART on Jeopardy question generation. "
                "Limitations include retrieval index latency and dependence on Wikipedia snapshot freshness."
            ),
            "meta": {
                "paper_id": "arxiv:2005.11401",
                "paper_title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                "short_label": "Lewis et al., 2020",
                "page": 6,
                "page_end": 6,
                "section": "Results",
                "source_type": "full_pdf",
                "is_ephemeral": False,
                "chunk_index": 1,
            },
        },
        {
            "id": "arxiv:2408.10343::chunk_0",
            "text": (
                "LegalBench-RAG evaluates retrieval precision and recall at k on 6,889 expert-annotated "
                "queries across PrivacyQA, CUAD, MAUD, and ContractNLI (79.7M characters). A lightweight "
                "LegalBench-RAG-mini subset of 776 queries supports rapid iteration."
            ),
            "meta": {
                "paper_id": "arxiv:2408.10343",
                "paper_title": "LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain",
                "short_label": "Pipitone et al., 2024",
                "page": 5,
                "page_end": 5,
                "section": "Evaluation",
                "source_type": "full_pdf",
                "is_ephemeral": False,
                "chunk_index": 0,
            },
        },
        {
            "id": "arxiv:2408.10343::chunk_1",
            "text": (
                "Limitations: Queries in LegalBench-RAG are answered by exactly one document, so multi-document "
                "reasoning and multi-hop synthesis are under-represented. Furthermore, the benchmark evaluates "
                "retrieval only and does not measure downstream LLM generation or citation accuracy."
            ),
            "meta": {
                "paper_id": "arxiv:2408.10343",
                "paper_title": "LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain",
                "short_label": "Pipitone et al., 2024",
                "page": 5,
                "page_end": 5,
                "section": "Limitations",
                "source_type": "full_pdf",
                "is_ephemeral": False,
                "chunk_index": 1,
            },
        },
        {
            "id": "arxiv:2401.15884::chunk_0",
            "text": (
                "Corrective Retrieval Augmented Generation (CRAG) introduces a lightweight T5-large retrieval "
                "evaluator that assigns confidence scores (Correct, Ambiguous, Incorrect) to retrieved documents. "
                "When retrieval fails, CRAG triggers external web search and decompose-then-recompose refinement."
            ),
            "meta": {
                "paper_id": "arxiv:2401.15884",
                "paper_title": "Corrective Retrieval Augmented Generation",
                "short_label": "Yan et al., 2024",
                "page": 2,
                "page_end": 2,
                "section": "Methodology",
                "source_type": "full_pdf",
                "is_ephemeral": False,
                "chunk_index": 0,
            },
        },
    ]


def load_demo_workspace(collection=None) -> dict[str, Any]:
    """
    Populate ChromaDB and pre-built demo artifacts so every PaperPilot tab
    works immediately without internet or LLM API calls.
    """
    col = collection or get_chroma_collection()
    chunks = _demo_chunks_payload()
    texts = [c["text"] for c in chunks]

    try:
        model = get_embedding_model()
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()
    except Exception:
        embeddings = np.ones((len(texts), 384), dtype=float).tolist()

    col.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[c["meta"] for c in chunks],
    )

    demo_papers = get_demo_papers()

    demo_reviews = {
        "arxiv:2005.11401": {
            "paper_id": "arxiv:2005.11401",
            "paper_title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "short_label": "Lewis et al., 2020",
            "source_type": "full_pdf",
            "audience_level": "Beginner",
            "summary_output": (
                "### Plain-English Summary\n"
                "RAG pairs a generative language model (BART) with a live neural search index (DPR over Wikipedia) "
                "so the model retrieves relevant facts before writing an answer [Lewis et al., 2020, p.1].\n\n"
                "### Key Contributions\n"
                "- Joint end-to-end training of retriever + seq2seq generator [Lewis et al., 2020, p.1].\n"
                "- Achieves 44.5 EM on Natural Questions while allowing hot-swappable knowledge updates [Lewis et al., 2020, p.6]."
            ),
            "critique_output": (
                "1. **Retrieval Latency & Memory**: Maintaining a dense FAISS index over millions of passages adds serving overhead [Lewis et al., 2020, p.6].\n"
                "2. **Corpus Reliance**: Experiments rely heavily on Wikipedia snapshots rather than noisy real-world enterprise corpora [Lewis et al., 2020, p.1]."
            ),
            "claim_check_output": (
                "- **Claim**: RAG updates factual knowledge without retraining -> ✅ **Supported** [Lewis et al., 2020, p.1].\n"
                "- **Claim**: Reduces hallucinations completely -> ⚠️ **Caveated**: improves factuality on Jeopardy, does not eliminate errors [Lewis et al., 2020, p.6]."
            ),
            "simplified_output": (
                "Think of RAG as an **open-book exam** for an AI: instead of memorizing every fact forever, "
                "it searches a textbook (Wikipedia index) first and cites the right page before answering!"
            ),
        },
        "arxiv:2408.10343": {
            "paper_id": "arxiv:2408.10343",
            "paper_title": "LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain",
            "short_label": "Pipitone et al., 2024",
            "source_type": "full_pdf",
            "audience_level": "Beginner",
            "summary_output": (
                "### Plain-English Summary\n"
                "LegalBench-RAG benchmarks how accurately RAG retrievers pinpoint minimal legal snippets across 6,889 queries "
                "and 79.7M characters of contracts [Pipitone et al., 2024, p.5].\n\n"
                "### Key Contributions\n"
                "- Repurposes PrivacyQA, CUAD, MAUD, and ContractNLI for exact span retrieval [Pipitone et al., 2024, p.5].\n"
                "- Releases LegalBench-RAG-mini (776 queries) for fast iteration [Pipitone et al., 2024, p.5]."
            ),
            "critique_output": (
                "1. **Single-Document Restriction**: Every query is answered by one document—no cross-document synthesis [Pipitone et al., 2024, p.5].\n"
                "2. **No End-to-End Generation Metrics**: Evaluates Precision/Recall@k only, not downstream answer accuracy [Pipitone et al., 2024, p.5]."
            ),
            "claim_check_output": (
                "- **Claim**: 6,889 queries across 79.7M characters -> ✅ **Supported** [Pipitone et al., 2024, p.5].\n"
                "- **Claim**: Proves downstream citation accuracy improves -> 🚩 **Unsupported**: generation is not measured [Pipitone et al., 2024, p.5]."
            ),
            "simplified_output": (
                "LegalBench-RAG tests whether an AI lawyer can highlight the **exact contract sentence** you need, "
                "instead of handing you a 50-page PDF!"
            ),
        },
    }

    demo_compare_df = pd.DataFrame(
        [
            {
                "Paper": "Lewis et al., 2020 — RAG for Knowledge-Intensive NLP",
                "Problem": "LLMs struggle to store and update factual knowledge in weights alone.",
                "Method": "Jointly trained DPR dense retriever + BART seq2seq generator.",
                "Dataset": "Natural Questions, TriviaQA, WebQuestions, MS-MARCO.",
                "Metrics": "Exact Match (EM), F1, human factuality.",
                "Results": "44.5 EM on Natural Questions; higher factual specificity.",
                "Limitations": "Index latency; depends on Wikipedia freshness.",
            },
            {
                "Paper": "Pipitone et al., 2024 — LegalBench-RAG",
                "Problem": "Lack of snippet-level retrieval benchmarks in legal AI.",
                "Method": "Span-level retrieval evaluation across 4 repurposed legal corpora.",
                "Dataset": "PrivacyQA, CUAD, MAUD, ContractNLI (6,889 queries).",
                "Metrics": "Precision@k and Recall@k.",
                "Results": "Exposes large drop on MAUD vs PrivacyQA; mini-split matches trends.",
                "Limitations": "Single-document queries only; no generation evaluation.",
            },
            {
                "Paper": "Yan et al., 2024 — Corrective RAG (CRAG)",
                "Problem": "Standard RAG hallucinates when retrieval returns irrelevant chunks.",
                "Method": "T5-large retrieval evaluator + web fallback + decompose-recompose.",
                "Dataset": "PopQA, Biography, PubHealth, Arc-Challenge.",
                "Metrics": "Accuracy, FactScore, EM.",
                "Results": "Outperforms vanilla RAG when initial retrieval is noisy.",
                "Limitations": "Adds evaluator inference latency and external web dependency.",
            },
        ]
    )

    demo_mindmap = {
        "center": "LegalBench-RAG (2024)",
        "branches": [
            {"topic": "Problem", "subtopics": ["No legal retrieval benchmark", "Coarse chunking hurts precision"]},
            {"topic": "Method", "subtopics": ["Span-level snippet matching", "Bi-encoder + Cohere reranker"]},
            {"topic": "Data & Metrics", "subtopics": ["6,889 queries / 79.7M chars", "Precision@k & Recall@k"]},
            {"topic": "Key Results", "subtopics": ["776-query mini benchmark", "Reranking boosts recall"]},
            {"topic": "Limitations", "subtopics": ["Single-document answers only", "No generation eval"]},
        ],
    }

    demo_quiz = [
        {
            "question": "Which four corpora form LegalBench-RAG?",
            "options": [
                "PrivacyQA, CUAD, MAUD, ContractNLI",
                "SQuAD, TriviaQA, HotpotQA, NQ",
                "PubMedQA, BioASQ, MedMCQA, USMLE",
                "GLUE, SuperGLUE, MMLU, GSM8K",
            ],
            "correct_index": 0,
            "explanation": "Repurposed from PrivacyQA, CUAD, MAUD, and ContractNLI [Pipitone et al., 2024, p.5].",
        },
        {
            "question": "What major limitation do the LegalBench-RAG authors explicitly note?",
            "options": [
                "Queries are answered by a single document only",
                "Only supports image-based PDFs",
                "Requires 100 GPUs to run evaluation",
                "Written entirely in synthetic French",
            ],
            "correct_index": 0,
            "explanation": "Single-document answers only; multi-hop reasoning is limited [Pipitone et al., 2024, p.5].",
        },
    ]

    demo_flashcards = [
        {"front": "How many queries are in LegalBench-RAG-mini?", "back": "776 queries (194 per dataset) [Pipitone et al., 2024, p.5]."},
        {"front": "What does CRAG do when retrieved chunks score 'Incorrect'?", "back": "Discards noisy chunks and triggers external web search + refinement [Yan et al., 2024, p.2]."},
        {"front": "Why can RAG update knowledge without retraining?", "back": "Because factual knowledge lives in a swappable non-parametric dense index [Lewis et al., 2020, p.1]."},
    ]

    sample_chunk_dict = {
        "chunk_id": "arxiv:2408.10343::chunk_1",
        "text": chunks[3]["text"],
        "paper_id": "arxiv:2408.10343",
        "paper_title": "LegalBench-RAG: A Benchmark for Retrieval-Augmented Generation in the Legal Domain",
        "short_label": "Pipitone et al., 2024",
        "page": 5,
        "section": "Limitations",
        "source_type": "full_pdf",
        "similarity": 0.89,
    }
    sample_chat = [
        {"role": "user", "content": "What are the main limitations of LegalBench-RAG?"},
        {
            "role": "assistant",
            "content": (
                "LegalBench-RAG queries are answered by a single document only, so it does not test cross-document "
                "or multi-hop synthesis [Pipitone et al., 2024, p.5]. Additionally, it evaluates retrieval metrics "
                "alone without measuring downstream LLM generation [Pipitone et al., 2024, p.5]."
            ),
            "chunks": [sample_chunk_dict],
            "verification": {
                "counts": {"green": 2, "yellow": 0, "red": 0},
                "trust_score": 100,
                "sentences": [
                    {
                        "badge": "green",
                        "label": "🟢 Supported",
                        "sentence": "LegalBench-RAG queries are answered by a single document only, so it does not test cross-document or multi-hop synthesis [Pipitone et al., 2024, p.5].",
                        "reason": "Directly stated in Limitations [Pipitone et al., 2024, p.5].",
                        "matched_source": "[Pipitone et al., 2024, p.5]",
                        "similarity": 0.91,
                    },
                    {
                        "badge": "green",
                        "label": "🟢 Supported",
                        "sentence": "Additionally, it evaluates retrieval metrics alone without measuring downstream LLM generation [Pipitone et al., 2024, p.5].",
                        "reason": "Directly stated in Limitations [Pipitone et al., 2024, p.5].",
                        "matched_source": "[Pipitone et al., 2024, p.5]",
                        "similarity": 0.88,
                    },
                ],
            },
            "query": "What are the main limitations of LegalBench-RAG?",
        },
    ]

    return {
        "papers": demo_papers,
        "selected": {p.paper_id: p for p in demo_papers},
        "reviews": demo_reviews,
        "compare_df": demo_compare_df,
        "mindmap": {"arxiv:2408.10343": demo_mindmap},
        "quizzes": {"arxiv:2408.10343": demo_quiz},
        "flashcards": {"arxiv:2408.10343": demo_flashcards},
        "chat_messages": sample_chat,
    }