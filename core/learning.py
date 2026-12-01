"""
Interactive learning tools, multilingual explanations (English, Hindi, Kannada),
and 2-minute gTTS audio briefings for PaperPilot.
"""

import io
import json
import re
from typing import Any, Optional

from gtts import gTTS

from core.agents import load_paper_context
from core.llm import generate_text

SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
}


def _extract_json(raw_text: str, expect_list: bool = True) -> Any:
    if not raw_text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).strip().strip("`")
    open_ch, close_ch = ("[", "]") if expect_list else ("{", "}")
    start = cleaned.find(open_ch)
    end = cleaned.rfind(close_ch)
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def translate_summary(
    summary_text: str,
    target_language: str,
    provider: str,
) -> str:
    """
    Explain/translate a paper summary into English, Hindi, or Kannada.
    Keeps key technical terms in parentheses for academic clarity.
    """
    if target_language == "English" or not summary_text.strip():
        return summary_text

    if target_language not in SUPPORTED_LANGUAGES:
        return summary_text

    sys_prompt = (
        f"You are an expert academic translator. Translate and clearly explain the research summary "
        f"into natural {target_language} (using native script). Keep specialized English technical terms "
        f"or paper citations like [Author, p.X] intact in parentheses where helpful."
    )
    user_prompt = f"Translate this research summary into {target_language}:\n\n{summary_text}"
    try:
        return generate_text(
            prompt=user_prompt,
            system_prompt=sys_prompt,
            provider=provider,
            temperature=0.2,
        )
    except Exception as exc:
        return f"⚠️ Could not translate to {target_language}: {exc}\n\n{summary_text}"


def generate_audio_briefing(
    paper_title: str,
    summary_text: str,
    language: str = "English",
    provider: str = "groq",
) -> dict[str, Any]:
    """
    Create a ~250-word spoken '2-minute briefing' script and synthesize MP3 bytes via gTTS.
    Returns {'audio_bytes': Optional[bytes], 'script': str, 'error': str}.
    """
    lang_code = SUPPORTED_LANGUAGES.get(language, "en")
    sys_prompt = (
        f"You are a science podcast host. Write a crisp, engaging ~220-word spoken 2-minute audio briefing "
        f"in {language} summarizing this paper for a researcher on the go. "
        "Do NOT include markdown symbols (*, #, brackets, bullet points) or URLs—write natural spoken sentences only."
    )
    user_prompt = f"Paper: {paper_title}\n\nSummary:\n{summary_text[:3500]}\n\nSpoken 2-minute briefing in {language}:"

    try:
        script = generate_text(
            prompt=user_prompt,
            system_prompt=sys_prompt,
            provider=provider,
            temperature=0.3,
        )
        # Strip stray markdown artifacts before TTS
        clean_script = re.sub(r"[#*_`\[\]]", "", script).strip()
    except Exception as exc:
        clean_script = re.sub(r"[#*_`\[\]]", "", summary_text[:1200]).strip()
        if not clean_script:
            return {"audio_bytes": None, "script": "", "error": f"Script generation failed: {exc}"}

    try:
        buf = io.BytesIO()
        tts = gTTS(text=clean_script, lang=lang_code, slow=False)
        tts.write_to_fp(buf)
        buf.seek(0)
        return {"audio_bytes": buf.getvalue(), "script": clean_script, "error": ""}
    except Exception as exc:
        return {
            "audio_bytes": None,
            "script": clean_script,
            "error": f"Audio synthesis failed ({exc}). You can still read the briefing script below.",
        }


def generate_paper_quiz(
    paper_id: str,
    provider: str,
    num_questions: int = 5,
    collection=None,
) -> list[dict[str, Any]]:
    """
    Generate multiple-choice comprehension questions grounded in the paper's chunks.
    """
    ctx = load_paper_context(paper_id, collection=collection, max_chars_per_bucket=5500)
    if not ctx:
        return []

    sys_prompt = (
        "You are an academic professor creating a comprehension quiz STRICTLY from the paper excerpts. "
        "Output ONLY a valid JSON array of objects, each with: "
        '{"question": str, "options": [4 short strings], "correct_index": int (0-3), "explanation": str with [Label, p.X]}.'
    )
    user_prompt = (
        f"Paper: {ctx['paper_title']} ({ctx['short_label']})\n\n"
        f"EXCERPTS:\n{ctx['full_digest']}\n\n"
        f"Create {num_questions} challenging MCQ questions testing problem, method, datasets, results, and limitations. "
        "Return JSON array only:"
    )

    try:
        raw = generate_text(
            prompt=user_prompt,
            system_prompt=sys_prompt,
            provider=provider,
            temperature=0.2,
        )
        parsed = _extract_json(raw, expect_list=True)
        if isinstance(parsed, list):
            valid: list[dict[str, Any]] = []
            for q in parsed:
                if (
                    isinstance(q, dict)
                    and q.get("question")
                    and isinstance(q.get("options"), list)
                    and len(q["options"]) == 4
                ):
                    idx = int(q.get("correct_index", 0))
                    idx = max(0, min(3, idx))
                    valid.append(
                        {
                            "question": str(q["question"]),
                            "options": [str(o) for o in q["options"]],
                            "correct_index": idx,
                            "explanation": str(q.get("explanation", "")),
                        }
                    )
            return valid
    except Exception:
        pass
    return []


def generate_paper_flashcards(
    paper_id: str,
    provider: str,
    num_cards: int = 6,
    collection=None,
) -> list[dict[str, str]]:
    """Generate study flashcards (front/back) grounded in the indexed paper."""
    ctx = load_paper_context(paper_id, collection=collection, max_chars_per_bucket=5500)
    if not ctx:
        return []

    sys_prompt = (
        "Create concise academic study flashcards strictly from the paper excerpts. "
        'Output ONLY a valid JSON array of objects: [{"front": "Question or term", "back": "Clear answer with [Label, p.X]"}].'
    )
    user_prompt = (
        f"Paper: {ctx['paper_title']} ({ctx['short_label']})\n\n"
        f"EXCERPTS:\n{ctx['full_digest']}\n\n"
        f"Create {num_cards} flashcards covering key ideas, metrics, datasets, and limitations. Return JSON array only:"
    )

    try:
        raw = generate_text(
            prompt=user_prompt,
            system_prompt=sys_prompt,
            provider=provider,
            temperature=0.2,
        )
        parsed = _extract_json(raw, expect_list=True)
        if isinstance(parsed, list):
            return [
                {"front": str(c.get("front", "")), "back": str(c.get("back", ""))}
                for c in parsed
                if isinstance(c, dict) and c.get("front") and c.get("back")
            ]
    except Exception:
        pass
    return []