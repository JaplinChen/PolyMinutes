"""Post-meeting summary: one LLM call per language, structure-checked, retried once.

The transcript is the input everyone already has; what a meeting produces is the part nobody wrote
down — what was decided and who left owning what. A model asked for that in free prose invents
structure on some days and skips it on others, so the reply is held to six labelled sections
(TITLE/SUMMARY/DECISIONS/ACTIONS/RISKS/OPEN_QUESTIONS) and a bad reply is sent back once with the parser's complaint
attached. JSON was tried first, but a long detailed summary leaves newlines and 「」 unescaped
inside the string and no longer parses; labelled sections carry multi-line prose verbatim. Three
languages in one call truncated the reply inside the token budget, hence one language per call.

A meeting too long for one prompt is read in parts first, each condensed into cited notes, and every
language is then written from those notes. Sampling it down instead, as this did until 2026-12, left
the model 29-69% of ten of the eleven real meetings, and a decision on a dropped line was just gone.
Its items then get a call of their own: a reply is about 2,300 tokens whatever it is asked for, so
prose and items in one reply kept 68 of 144 key points measured on three meetings, apart 88.

Pure orchestration: the chat callable comes from the caller (refine.anthropic_chat or ollama_chat,
so the privacy choice made there carries over) and nothing here touches the store.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable

from . import config, jobs
from .translate import language_name

log = logging.getLogger("polyminutes")

# About 12,000 tokens with the per-line tags and the rules, measured on a real meeting, out of the
# summary stage's num_ctx=16384. The rest is the reply's.
INPUT_BUDGET = 12_000

RULES_PATH = config.ROOT / "summary_rules.md"

DEFAULT_RULES = "\n".join([
    "- 標題一句話",
    "- 摘要客觀轉述會議內容，不加評論",
    "- 決議＝已拍板的事",
    "- 行動項目＝誰要去做什麼",
    "- 沒有就留空陣列，不要硬湊",
])


@dataclass
class SummaryLine:
    speaker: str
    lang: str
    text: str
    id: int = 0  # transcript line id, so a summary item can cite the line it came from


def item_text(x) -> str:
    """A summary item's text, whether it is a new {text, line} dict or an old bare string.

    Summaries stored before citations were added hold plain strings; readers (export, the ask
    index) must keep working against both shapes without a migration.
    """
    return x.get("text", "") if isinstance(x, dict) else str(x)


def target_chars(total_chars: int) -> int:
    """Summary length scales with the transcript, within reason either way.

    The detailed-record rules want a rich narrative that keeps quotes, the interaction chain and a
    per-participant rundown, so the ceiling is generous — a long meeting earns a long summary.
    """
    return max(400, min(8000, total_chars // 6))


def load_rules() -> str:
    """User-editable format rules; the built-in default when the file does not exist."""
    if RULES_PATH.is_file():
        return RULES_PATH.read_text(encoding="utf-8")
    return DEFAULT_RULES


def sample(lines: list[SummaryLine], budget_chars: int = INPUT_BUDGET) -> tuple[list[SummaryLine], bool]:
    """Cut an over-budget transcript by evenly-spaced sampling, per speaker.

    Truncating from the front would summarize the first hour of a two-hour meeting. Sampling
    per speaker keeps each participant's share of the floor, so a quiet decision-maker is not
    sampled out by a talkative colleague.
    """
    total = sum(len(l.text) for l in lines)
    if total <= budget_chars:
        return lines, False

    ratio = budget_chars / total
    by_speaker: dict[str, list[int]] = {}
    for i, line in enumerate(lines):
        by_speaker.setdefault(line.speaker, []).append(i)

    kept: list[int] = []
    for indices in by_speaker.values():
        n = max(1, round(len(indices) * ratio))
        step = len(indices) / n
        kept += [indices[int(k * step)] for k in range(n)]
    kept.sort()

    # The per-speaker floor of one line each keeps a quiet voice in, but with many speakers those
    # floors add up: a meeting with more speakers than the budget has room for came back over
    # budget — 100 speakers of one long line each returned all of them, defeating the cap the whole
    # function exists to enforce. Cap the result with a second even pass, chronological so the
    # thinning is spread across the meeting rather than taken off one end.
    kept_chars = sum(len(lines[i].text) for i in kept)
    if kept_chars > budget_chars and len(kept) > 1:
        keep_n = max(1, round(len(kept) * budget_chars / kept_chars))
        step = len(kept) / keep_n
        kept = [kept[int(k * step)] for k in range(keep_n)]

    return [lines[i] for i in kept], True


# Pre-meeting notes past this many characters are truncated before the prompt. They are context,
# not the subject; a whole slide deck pasted in would crowd out the transcript that is.
REFERENCE_BUDGET = 2000


def _context(speakers: dict[str, str] | None, reference: str) -> list[str]:
    parts = []
    # Reference before the transcript: the model reads the meeting's own agenda, attendees and terms
    # first, so a mis-heard product name or an unstated priority is corrected against it. Marked as
    # background, not content, so nothing here is summarised as if it had been said.
    if reference := reference.strip():
        parts += ["", "Background notes provided before the meeting (context only, not spoken):",
                  reference[:REFERENCE_BUDGET]]
    # Who each code is, with their department where known: stance ("the QA lead objected") can be
    # read from role instead of guessed from tone. Only named codes are listed — an S7 nobody named
    # tells the model nothing it cannot see in the transcript.
    if speakers:
        parts += ["", "Speakers:"] + [f"{code} = {label}" for code, label in speakers.items()]
    return parts


def _transcript(lines: list[SummaryLine]) -> list[str]:
    return ["", "Transcript (each line is tagged [line_id]):"] + [
        f"[{l.id}] {l.speaker}({l.lang}): {l.text}" for l in lines]


def split(lines: list[SummaryLine], budget_chars: int = INPUT_BUDGET) -> list[list[SummaryLine]]:
    """Consecutive parts of about equal size, as few as fit the budget. Equal, not filled in turn:
    that leaves a last part of a few lines, which would get as much of the notes as an hour does."""
    total = sum(len(l.text) for l in lines)
    count = max(1, -(-total // budget_chars))
    parts: list[list[SummaryLine]] = [[] for _ in range(count)]
    seen = 0
    for line in lines:
        parts[min(count - 1, seen * count // max(1, total))].append(line)
        seen += len(line.text)
    return [p for p in parts if p]


def build_notes_prompt(lines: list[SummaryLine], lang: str, part: int, parts: int, chars: int,
                       speakers: dict[str, str] | None = None, reference: str = "") -> str:
    return "\n".join([
        f"This is part {part} of {parts} of one meeting's transcript. Take notes on it, in "
        f"{language_name(lang)}, for a colleague who will write the full minutes from your notes alone.",
        *_context(speakers, reference),
        *_transcript(lines),
        "",
        f"Write about {chars} characters of notes, one point per line, in the order it was said:",
        "- <the point> [<line_id>]",
        "",
        "Cover the whole part evenly, through to its last line. Never leave out a decision, a task",
        "and who takes it, a deadline, a risk, an objection or an unanswered question.",
        "Keep numbers, dates, names, product codes, reasons and telling quotes exactly.",
        "Say who said it, by speaker code. Say whether it was decided or only suggested.",
        "Every line ends with one [line_id] from the transcript above. No headings, nothing else.",
    ])


def parse_notes(raw: str, source: list[SummaryLine]) -> list[SummaryLine]:
    """Notes as transcript lines, so the summary prompt and its citation check take them as they are.

    Speaker and language come from the cited line, not from the model. A note that cites no real line
    is dropped: it is a heading, or a claim nobody could check.
    """
    by_id = {l.id: l for l in source}
    notes = []
    for item in _bullets(raw):
        text, line = _pull_citation(item, frozenset(by_id))
        if text and line in by_id:
            notes.append(SummaryLine(by_id[line].speaker, by_id[line].lang, text, line))
    return notes


def condense(lines: list[SummaryLine], lang: str, chat: Callable[[str], str],
             speakers: dict[str, str] | None = None, reference: str = "",
             on_part: Callable[[int, int], None] = lambda done, parts: None) -> list[SummaryLine]:
    """The whole meeting as cited notes that fit one prompt."""
    # The background notes ride in every part's prompt, so they come out of its room: measured, a
    # full part and full background left the reply too little of the window.
    parts = split(lines, INPUT_BUDGET - len(reference.strip()[:REFERENCE_BUDGET]))
    share = INPUT_BUDGET // len(parts)
    out: list[SummaryLine] = []
    for i, part in enumerate(parts, 1):
        on_part(i - 1, len(parts))
        prompt = build_notes_prompt(part, lang, i, len(parts), share, speakers, reference)
        notes = parse_notes(chat(prompt), part) or parse_notes(chat(prompt), part)
        if not notes:
            log.warning("summary: no usable notes for part %d of %d, sampling it", i, len(parts))
        # Sampled either way: notes that overran their share, or the part itself when there are none.
        out += sample(notes or part, share)[0]
    return out


_CONDENSED = ["", "The transcript below is condensed: notes taken in order over the whole meeting,",
              "each tagged with the line it came from."]


def build_items_prompt(notes: list[SummaryLine], lang: str, speakers: dict[str, str] | None = None,
                       reference: str = "") -> str:
    return "\n".join([
        "List what came out of this meeting, from the notes below. Write everything in "
        f"{language_name(lang)}.",
        *_context(speakers, reference),
        *_CONDENSED,
        *_transcript(notes),
        "",
        "Reply in exactly these four labelled sections, nothing before or after:",
        "DECISIONS:",
        "- <one decision> || <line_id it came from>",
        "ACTIONS:",
        "- <what to do> || <speaker code of who does it, or blank> || <line_id it came from>",
        "RISKS:",
        "- <one risk or thing still to confirm> || <line_id it came from>",
        "OPEN_QUESTIONS:",
        "- <one unanswered question, unaligned issue or inference> || <line_id it came from>",
        "",
        "Go through the notes from the first to the last. Every decision, task, deadline, risk and unanswered",
        "question in them becomes an item of its own, however many that makes. Merge only items that say the same thing.",
        "Keep who, what, numbers and dates in the item. A suggestion nobody agreed to is not a decision.",
        "Use the speaker codes exactly as they appear. End every item with the [line_id] it is drawn from.",
        "A section may be empty.",
    ])


def build_prompt(lines: list[SummaryLine], lang: str, rules: str,
                 speakers: dict[str, str] | None = None, condensed: bool = False,
                 total_chars: int | None = None, reference: str = "") -> str:
    """One language per call — a multi-language reply truncates inside the token budget."""
    # Length target is set by the whole meeting, not by however short its notes are.
    total = total_chars if total_chars is not None else sum(len(l.text) for l in lines)
    target = target_chars(total)

    parts = [
        f"Summarize this meeting transcript. Write everything in {language_name(lang)}.",
        "",
        "Rules:",
        rules,
        "",
        f"The summary text should be about {target} characters.",
    ]
    parts += _context(speakers, reference)
    if condensed:
        parts += _CONDENSED
    parts += _transcript(lines)

    # A long detailed summary does not survive being wrapped in a JSON string — local models leave
    # the newlines and 「」 quotes inside it unescaped and the JSON no longer parses. Labelled
    # sections carry multi-line prose verbatim, and this side reassembles the object.
    parts += [
        "",
        "Reply in exactly these six labelled sections, nothing before or after:",
        "TITLE: <one sentence>",
        "SUMMARY:",
        "<the summary; may span many lines>",
        "DECISIONS:",
        "- <one decision per line, or leave this section empty> || <line_id it came from>",
        "ACTIONS:",
        "- <what to do> || <speaker code, or blank> || <line_id it came from>",
        "RISKS:",
        "- <one risk or thing still to confirm> || <line_id it came from>",
        "OPEN_QUESTIONS:",
        "- <one unaligned issue, unsupported assumption or inference> || <line_id it came from>",
        "",
        "Use the speaker codes exactly as they appear in the transcript; leave blank when unclear.",
        "End every DECISIONS/ACTIONS/RISKS/OPEN_QUESTIONS item with the [line_id] of the transcript",
        "line it is drawn from, so a reader can jump to it. Leave the line_id blank only when no single",
        "line applies.",
        "Every section except TITLE and SUMMARY may be empty — do not invent items to fill them.",
        "Put anything you are inferring rather than that was said outright in OPEN_QUESTIONS,",
        "never in SUMMARY as if it were fact.",
        "",
        # Last, because the rules and the transcript are mostly Chinese: told only in the first line,
        # the model wrote the English summary's prose in Chinese for ten of twelve stored meetings.
        f"Write the whole reply in {language_name(lang)}, including the SUMMARY text and any headings in it,",
        "whatever language the rules and the transcript are in. Only the section labels stay as shown.",
        "Put no line ids inside TITLE or SUMMARY.",
    ]
    return "\n".join(parts)


_SECTION = re.compile(
    r"^\s*(TITLE|SUMMARY|DECISIONS|ACTIONS|RISKS|OPEN_QUESTIONS)\s*:\s*(.*)$", re.IGNORECASE)


def _bullets(block: str) -> list[str]:
    out = []
    for line in block.splitlines():
        line = line.strip()
        if line.startswith(("-", "•", "*")):
            line = line[1:].strip()
        if line:
            out.append(line)
    return out


def _cite(raw_id: str, valid_lines: frozenset[int]) -> int | None:
    """The line_id a model appended, verified against the transcript's real ids.

    A number that names no line is the model inventing a citation — the same failure the ask path
    drops. Here the item's text is still worth keeping, so an unverifiable id becomes None (the page
    shows the item without a jump) rather than dropping the whole item. With no set supplied — a test
    calling parse_response directly — a well-formed number is trusted as-is.
    """
    raw_id = raw_id.strip().lstrip("[#").rstrip("]")
    if not raw_id.lstrip("-").isdigit():
        return None
    line_id = int(raw_id)
    if valid_lines and line_id not in valid_lines:
        return None
    return line_id


# The transcript-style [id] models emit inline instead of the asked-for "|| id" — sometimes wrapped
# in （）, sometimes a range [a]-[b], sometimes several ids in one bracket ([31, 98]) or a stray
# trailing "|" — at the very end of an item. qwen/gemma reach for this bracket form (it matches how
# the transcript itself is tagged) far more reliably than the "||" convention, so the parser accepts
# all of these and takes the first id (each id points at a supporting line; any one is a valid jump).
# The first bracket is required — a bare trailing number is content ("第 31 項"), not a citation, and
# only a bracketed id is stripped. After it, any run of more ids/brackets/ranges/pipes/commas is eaten
# too, so `| [31], [98]` and `[125]、[130]` leave clean text. The captured group is the first id.
_TRAIL_CITE = re.compile(
    r"[\s(（|｜&＆]*\[(\d+)(?:\s*[,，、~\-–]\s*\d+)*\]"
    r"(?:[\s,，、|｜~\-–&＆]*\[?\d+(?:\s*[,，、~\-–]\s*\d+)*\]?)*"
    r"[)）\s。，,.、|｜&＆]*$")


def _first_valid_id(citation: str, valid_lines: frozenset[int]) -> int | None:
    """First id in a trailing citation that verifies. The model lists several supporting lines and
    the first is often wrong while a later one is real — measured on session 3, `[17445, 17446]` had
    17446 valid but 17445 not — so every id is tried, not just the first. With no valid set (a test
    calling parse_response directly) the first id is trusted as before."""
    ids = [int(x) for x in re.findall(r"\d+", citation)]
    if not ids:
        return None
    if not valid_lines:
        return ids[0]
    return next((i for i in ids if i in valid_lines), None)


def _pull_citation(item: str, valid_lines: frozenset[int]) -> tuple[str, int | None]:
    """Split an item into (text, verified line_id), accepting `... || 12` or a trailing `[12]`."""
    head, sep, tail = item.rpartition("||")
    if sep:
        line = _cite(tail, valid_lines)
        if line is not None:
            return head.strip(), line
    m = _TRAIL_CITE.search(item)
    if m:
        line = _first_valid_id(m.group(0), valid_lines)
        if line is not None:
            return item[:m.start()].rstrip(), line
    return item.strip(), None


def _split_citation(item: str, valid_lines: frozenset[int]) -> tuple[str, str, int | None]:
    """Pull (clean text, speaker, verified line id) out of one bullet.

    Small models don't hold to `<text> || <speaker> || <id>`; measured on the 2026-08-05 meeting they
    also emit `|| 12`, a trailing `[12]`, several ids (`[31, 98]` or `[31], [98]`), a speaker slipped
    into the citation slot (`|| 總經理 [31]`), and the doubled `text [12] || 總經理 || [12]`. Splitting
    on every `||`, the text is the first segment (with its own trailing `[id]` stripped so an inline
    citation does not survive in the shown text), the line is the first verified id in any segment,
    and a non-id segment is the speaker. Callers that have no speaker field simply ignore it.
    """
    parts = item.split("||")
    text, line = _pull_citation(parts[0], valid_lines)
    speaker = ""
    for seg in parts[1:]:
        seg = seg.strip()
        if not seg:
            continue
        _, seg_line = _pull_citation(seg, valid_lines)
        cited = seg_line if seg_line is not None else _cite(seg, valid_lines)
        if cited is not None:
            if line is None:
                line = cited
        elif not speaker:
            speaker = seg
    # A citation the model joined with "&&" instead of "[id]" (qwen/gemma both do it) leaves the
    # "&&" behind once the id is stripped; clear a trailing run of it and of stray pipes. A "&&" left
    # mid-text is the model using it as a conjunction ("A && B") — `_deamp` turns that into a comma.
    return _deamp(text).rstrip(" 　&＆|｜").rstrip(), speaker, line


# "&&" / "＆＆" is never real content — the model reaches for it as "and". A single "&" is left alone
# (R&D, A&B). Collapsed to a comma with its surrounding spaces so "A && B" reads "A，B".
_AMP2 = re.compile(r"\s*[&＆]{2,}\s*")


def _deamp(text: str) -> str:
    return _AMP2.sub("，", text).strip()


def _cited_bullets(block: str, valid_lines: frozenset[int]) -> list[dict]:
    """Bullets of `<text>` with an optional trailing citation; these sections carry no speaker."""
    out = []
    for item in _bullets(block):
        text, _speaker, line = _split_citation(item, valid_lines)
        if not text:
            continue
        out.append({"text": text, "line": line})
    return out


def _sections(raw: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in raw.splitlines():
        m = _SECTION.match(line)
        if m:
            current = m.group(1).upper()
            sections[current] = [m.group(2)] if m.group(2).strip() else []
        elif current is not None:
            sections[current].append(line)
    return sections


_PROSE_IDS = re.compile(r"\s*\[\d[\d\s,，、~\-–]*\]")
_HAN = re.compile(r"[\u4e00-\u9fff]")


def in_wrong_language(text: str, lang: str) -> bool:
    """Chinese prose where another language was asked for. A fifth leaves room for people's names."""
    return lang.split("-")[0] not in ("zh", "ja") and len(_HAN.findall(text)) > len(text) / 5


def parse_response(raw: str, valid_speakers: frozenset[str] = frozenset(),
                   valid_lines: frozenset[int] = frozenset()) -> dict:
    """Split the labelled sections; a missing title or summary raises so the retry loop can say so."""
    sections = _sections(raw)
    title = _deamp("\n".join(sections.get("TITLE", [])))
    # Line ids in the prose are noise to a reader: only the items below turn one into a link.
    summary = _PROSE_IDS.sub("", _deamp("\n".join(sections.get("SUMMARY", []))))
    if not title:
        raise ValueError(f"missing TITLE section: {raw[:200]!r}")
    if not summary:
        raise ValueError(f"missing SUMMARY section: {raw[:200]!r}")
    if len(sections) <= 2:
        # A summary that looped until the token cap cut it off never reaches the sections after it.
        raise ValueError(f"reply stops inside SUMMARY: {raw[-200:]!r}")
    return {"title": title, "summary": summary, **_items(sections, valid_speakers, valid_lines)}


def _items(sections: dict[str, list[str]], valid_speakers: frozenset[str],
           valid_lines: frozenset[int]) -> dict:
    decisions = _cited_bullets("\n".join(sections.get("DECISIONS", [])), valid_lines)

    clean_actions = []
    for item in _bullets("\n".join(sections.get("ACTIONS", []))):
        # ACTIONS keep the speaker `_split_citation` finds; the other three sections drop it.
        text, speaker, line = _split_citation(item, valid_lines)
        if not text:
            continue
        # A speaker code the transcript never contained is the model inventing an owner — the same
        # failure the citation path drops outright. Here the action text is still worth keeping, so
        # the false attribution is cleared to "" (the page shows "unassigned") rather than the whole
        # item. When no set is supplied — a test calling parse_response directly — nothing is dropped.
        if valid_speakers and speaker and speaker not in valid_speakers:
            speaker = ""
        clean_actions.append({"text": text, "speaker": speaker, "line": line})

    risks = _cited_bullets("\n".join(sections.get("RISKS", [])), valid_lines)
    open_questions = _cited_bullets("\n".join(sections.get("OPEN_QUESTIONS", [])), valid_lines)

    return {"decisions": decisions, "actions": clean_actions,
            "risks": risks, "open_questions": open_questions}


def retry_prompt(original: str, bad_reply: str, error: str) -> str:
    return "\n".join([
        original,
        "",
        "Your previous reply was rejected:",
        f"  error: {error}",
        f"  reply: {bad_reply[:500]}",
        "Answer again using ONLY the six labelled sections above. No other text.",
    ])


def _cited_count(parsed: dict) -> tuple[int, int]:
    """(items carrying a line id, total items) across the four cited sections."""
    cited = total = 0
    for sec in ("decisions", "actions", "risks", "open_questions"):
        for it in parsed.get(sec, []):
            total += 1
            cited += it.get("line") is not None
    return cited, total


def retry_cite_prompt(original: str, bad_reply: str) -> str:
    """A well-formed reply that cited nothing — the model dropped the id convention for the whole
    answer. Ask again, spelling out that every item must end with its supporting line id."""
    return "\n".join([
        original,
        "",
        "Your previous reply was well-formed but cited no line ids, so nothing links back to the "
        "transcript. Answer again, ending every decision, action, risk and open-question with the "
        "supporting line id as `[<id>]`, using only ids shown in the excerpt above.",
        f"  previous reply: {bad_reply[:400]}",
    ])


def max_tokens_for(target: int) -> int:
    # Double the character target covers CJK tokenization plus the labelled-section overhead
    # (title, decisions, actions, risks, open_questions).
    return target * 2 + 800


def summarize(lines: list[SummaryLine], languages: list[str], chat: Callable[[str], str],
              speakers: dict[str, str] | None = None,
              should_stop: Callable[[], bool] | None = None,
              reference: str = "",
              on_progress: Callable[[int, int], None] = lambda done, total: None) -> tuple[dict, str]:
    """One summary per language; a language whose reply fails schema twice is simply missing."""
    rules = load_rules()
    errors: list[Exception] = []
    out: dict[str, dict] = {}
    last_failed = False

    def ask(prompt: str) -> str:
        """An empty reply for a call that failed, so one timeout costs its part or its language and
        not the many minutes of work around it. Two in a row with nothing written yet is a model
        that is down: at 900 s a timeout, trying every part and language would take hours."""
        nonlocal last_failed
        try:
            reply = chat(prompt)
            last_failed = False
            return reply
        except jobs.Cancelled:
            raise
        except Exception as exc:
            log.exception("summary: a model call failed")
            errors.append(exc)
            if last_failed and not out:
                raise
            last_failed = True
            return ""

    total = sum(len(l.text) for l in lines)
    condensed = total > INPUT_BUDGET and bool(languages)
    # Once, in the first language, and shared: each language re-reading the meeting would cost three
    # times the calls and let the three summaries disagree about what happened.
    steps = len(languages)

    def on_part(done: int, parts: int) -> None:
        nonlocal steps
        steps = parts + len(languages)
        on_progress(done, steps)

    shown = condense(lines, languages[0], ask, speakers, reference, on_part) if condensed else lines
    # The codes the transcript actually uses. The model is told to use these exactly; this is what
    # holds it to that when it does not.
    valid = frozenset(l.speaker for l in lines if l.speaker)
    # Only the ids the model was shown can be cited; a long meeting is condensed, so an id outside its
    # notes is as invented as one that never existed.
    valid_lines = frozenset(l.id for l in shown if l.id)

    for i, lang in enumerate(languages):
        if should_stop and should_stop():
            break
        on_progress(steps - len(languages) + i, steps)
        prompt = build_prompt(shown, lang, rules, speakers, condensed, total_chars=total,
                              reference=reference)
        raw = ask(prompt)
        try:
            parsed = parse_response(raw, valid, valid_lines)
        except ValueError as first:
            try:
                raw = ask(retry_prompt(prompt, raw, str(first)))
                parsed = parse_response(raw, valid, valid_lines)
            except ValueError:
                continue  # both schema attempts failed; recorded as missing (status below)

        out[lang] = parsed  # kept from here on, whatever becomes of the calls that improve on it
        if in_wrong_language(parsed["summary"], lang):
            try:
                retried = parse_response(ask(retry_prompt(
                    prompt, raw, f"SUMMARY is in Chinese; write it in {language_name(lang)}")), valid, valid_lines)
                if not in_wrong_language(retried["summary"], lang):
                    out[lang] = parsed = retried
            except ValueError:
                pass
        if condensed:
            sections = _sections(ask(build_items_prompt(shown, lang, speakers, reference)))
            items = _items(sections, valid, valid_lines)
            # OPEN_QUESTIONS is the last section: without it the reply was cut off or never came.
            if "OPEN_QUESTIONS" in sections and _cited_count(items)[0] >= _cited_count(parsed)[0]:
                parsed.update(items)

        # Well-formed but every citation dropped, though the excerpt had ids to cite: the model
        # abandoned the "[id]" convention for the whole reply — a frequent local-model collapse that
        # the schema retry above does not catch, since the sections are all present. One more try
        # nudging the format; keep it only if it actually cites, else keep the (uncited) content.
        if valid_lines:
            cited, items = _cited_count(parsed)
            if items and not cited:
                try:
                    retried = parse_response(ask(retry_cite_prompt(prompt, raw)), valid, valid_lines)
                    if _cited_count(retried)[0]:
                        parsed = retried
                except ValueError:
                    pass
        out[lang] = parsed

    if errors and not out:
        # Raised, not returned: "failed" is stored over the summary the meeting already had, and a
        # model that is merely switched off should not cost it that.
        raise errors[-1]
    if len(out) == len(languages):
        return out, "ok"
    return out, "partial" if out else "failed"
