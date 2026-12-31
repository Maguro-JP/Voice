"""Adaptive Japanese recording prompt selection."""
from dataclasses import dataclass
from importlib.resources import files

@dataclass(frozen=True, slots=True)
class RecordingPrompt:
    prompt_id: str
    category: str
    text: str

def _load_corpus() -> tuple[RecordingPrompt, ...]:
    """Phoneme-balanced sentences of the public-domain ITA corpus."""
    text = files("myvoice").joinpath("data/ita_corpus.tsv").read_text(encoding="utf-8")
    rows = (line.split("\t") for line in text.splitlines() if line and not line.startswith("#"))
    return tuple(RecordingPrompt(prompt_id, category, sentence) for prompt_id, category, sentence in rows)

PROMPT_BANK = (
    RecordingPrompt("vowels-01", "vowels", "あおい空を見上げて、ゆっくり息を吸いました。"),
    RecordingPrompt("consonants-01", "consonants", "新しい資料を確認して、必要な情報を整理します。"),
    RecordingPrompt("japanese-special-01", "japanese_special", "きっぷを買って、ちょっと待ってください。"),
    RecordingPrompt("intonation-01", "intonation", "本当にこれで大丈夫ですか？"),
    RecordingPrompt("intonation-02", "intonation", "今日はここまでにして、また明日続けましょう。"),
    RecordingPrompt("conversation-01", "conversation", "そうですね。私もその考えに賛成です。"),
    RecordingPrompt("emotion-01", "emotion", "やった！ ついに完成しました。"),
    RecordingPrompt("emotion-02", "emotion", "それは残念でしたね。無理をしないでください。"),
    RecordingPrompt("pace-01", "pace", "落ち着いて、ひとつずつ、はっきり話します。"),
) + _load_corpus()

def select_next_prompt(completed_prompt_ids: set[str] | frozenset[str],
                       category_counts: dict[str, int] | None = None) -> RecordingPrompt | None:
    completed = set(completed_prompt_ids)
    candidates = [p for p in PROMPT_BANK if p.prompt_id not in completed]
    if not candidates:
        return None
    counts = category_counts or {}
    return min(candidates, key=lambda p: (counts.get(p.category, 0), p.prompt_id))

def coverage_summary(completed_prompt_ids: set[str] | frozenset[str]) -> dict[str, int]:
    completed = set(completed_prompt_ids)
    return {category: sum(p.category == category and p.prompt_id in completed for p in PROMPT_BANK)
            for category in sorted({p.category for p in PROMPT_BANK})}
