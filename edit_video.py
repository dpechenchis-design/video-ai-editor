import os
import re
import json
import subprocess
from pathlib import Path

# ---------------- CONFIG ----------------
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

WHISPER_BIN = os.path.expanduser("~/Library/Python/3.9/bin/whisper")
WHISPER_MODEL = "small"
WHISPER_LANGUAGE = "English"

# Silence detection
SILENCE_NOISE_DB = -30          # volume threshold for silence (dB)
SILENCE_MIN_DURATION = 0.35     # min silence duration to cut (seconds)

# Edge pad so we don't clip the start/end of speech
EDGE_PAD = 0.04

# Drop any surviving keep-interval shorter than this — these are "orphan" fragments
# left between aggressive repeat/filler cuts and never contain meaningful speech.
# Keeping them produces 1-frame audio/video glitches at the concat joins.
MIN_KEEP_DURATION = 0.30

# Vertical output for Reels/TikTok/Shorts
VERTICAL_OUTPUT = True

# After rendering, re-transcribe the FINAL video and rebuild the SRT from it.
# Catches cases where whisper's word-level timings on the original bled into
# a dropped region, leaving kept audio uncaptioned.
REGENERATE_SRT_FROM_FINAL = True

# Before the full render, do a fast audio-only pass: cut audio, re-transcribe,
# run all repeat detectors on the fresh transcript. Restarts that whisper
# smoothed into one segment on the raw original become visible once the
# silences between attempts are compressed. Auto-injects the findings as
# additional drops on the original timeline. ~1 extra whisper pass per video.
USE_VERIFICATION_PASS = True

# Grammar correction on final subtitles via Anthropic API
USE_GRAMMAR_CORRECTION = True
ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"

# LLM-based false-start / rephrase-repeat detection (keeps only the final polished version)
USE_LLM_REPEAT_DETECTION = True
LLM_REPEAT_MODEL = "claude-sonnet-4-6"

# Mechanical fuzzy repeat detection (works without an API key)
USE_FUZZY_REPEAT_DETECTION = True
FUZZY_SEG_OVERLAP = 0.6          # fraction of A's content words that must recur in a later B
FUZZY_LOOKAHEAD_SEC = 25.0        # time window for comparing segments / n-grams
FUZZY_NGRAM_MIN = 3               # min content-word n-gram length to consider a repeat
FUZZY_PREFIX_MIN_COMMON = 2       # min content-word prefix overlap between tail-of-A and head-of-B
FUZZY_PREFIX_TAIL_SEC = 5.0       # matched tail of A must begin within this many seconds of A's end

# Fillers that are almost always safe to drop
HARD_FILLERS = {
    "um", "umm", "ummm", "uh", "uhh", "uhhh",
    "er", "err", "ah", "ahh", "eh",
    "hmm", "hm", "mm", "mmm",
}

# Fillers that are dropped ONLY when they appear as interjections
# (surrounded by pauses on both sides). Set to empty set to disable.
SOFT_FILLERS = {"like", "basically", "literally", "honestly"}
SOFT_FILLER_MIN_GAP = 0.22  # seconds of silence on BOTH sides required

# Subtitle line formatting
SUB_MAX_CHARS = 32
SUB_MAX_DURATION = 3.0
SUB_MAX_GAP = 0.6

# Per-video manual drops on the ORIGINAL timeline, keyed by file stem.
# Use this for restarts/repeats that whisper smooths into one segment
# and therefore no automatic detector can see (e.g. the speaker said
# a sentence twice but whisper only transcribed it once).
MANUAL_DROPS = {
    # "IMG_3676": [(156.47, 158.04)],  # (kept for reference — verification pass auto-catches this now)
}
# ----------------------------------------


def run(cmd):
    print("RUN:", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True)


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def sec_to_srt_time(sec: float) -> str:
    sec = max(0.0, sec)
    hours = int(sec // 3600)
    minutes = int((sec % 3600) // 60)
    seconds = int(sec % 60)
    milliseconds = int(round((sec - int(sec)) * 1000))
    if milliseconds == 1000:
        seconds += 1
        milliseconds = 0
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


# ---------------- TRANSCRIPTION ----------------

def transcribe_video(video_path: Path):
    json_path = OUTPUT_DIR / f"{video_path.stem}.json"
    if not json_path.exists():
        run([
            WHISPER_BIN,
            str(video_path),
            "--model", WHISPER_MODEL,
            "--language", WHISPER_LANGUAGE,
            "--word_timestamps", "True",
            "--output_format", "json",
            "--output_dir", str(OUTPUT_DIR),
        ])
    else:
        print(f"CACHE: reusing {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["segments"]


def flatten_words(segments):
    """Return a flat list of word dicts with normalized text and timestamps."""
    words = []
    for seg in segments:
        for w in seg.get("words", []) or []:
            raw = w.get("word", "").strip()
            norm = normalize_text(raw)
            if not norm:
                continue
            try:
                start = float(w["start"])
                end = float(w["end"])
            except (KeyError, TypeError):
                continue
            if end <= start:
                continue
            words.append({"raw": raw, "norm": norm, "start": start, "end": end})
    return words


# ---------------- FFMPEG HELPERS ----------------

def get_duration(video_path: Path) -> float:
    result = subprocess.run(
        ["ffmpeg", "-i", str(video_path)],
        capture_output=True, text=True,
    )
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", result.stderr)
    if not m:
        raise RuntimeError("cannot read duration")
    h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600 + mi * 60 + s


def detect_silences(video_path: Path, noise_db: float, min_duration: float):
    print(f"RUN: silencedetect on {video_path}")
    result = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(video_path),
         "-af", f"silencedetect=noise={noise_db}dB:d={min_duration}",
         "-f", "null", "-"],
        capture_output=True, text=True,
    )
    silences = []
    cur = None
    for line in result.stderr.splitlines():
        if "silence_start" in line:
            m = re.search(r"silence_start:\s*(-?[\d.]+)", line)
            if m:
                cur = max(0.0, float(m.group(1)))
        elif "silence_end" in line and cur is not None:
            m = re.search(r"silence_end:\s*([\d.]+)", line)
            if m:
                silences.append((cur, float(m.group(1))))
                cur = None
    return silences


# ---------------- DROP DETECTION ----------------

def find_filler_intervals(words):
    """Drop hard fillers unconditionally, soft fillers only when isolated."""
    drop = []
    for i, w in enumerate(words):
        if w["norm"] in HARD_FILLERS:
            drop.append((w["start"], w["end"]))
            continue
        if w["norm"] in SOFT_FILLERS:
            prev_gap = w["start"] - words[i - 1]["end"] if i > 0 else 999
            next_gap = words[i + 1]["start"] - w["end"] if i + 1 < len(words) else 999
            if prev_gap >= SOFT_FILLER_MIN_GAP and next_gap >= SOFT_FILLER_MIN_GAP:
                drop.append((w["start"], w["end"]))
    return drop


def find_repeated_word_intervals(words):
    """'I I I want' -> drop all but the last repetition."""
    drop = []
    i = 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1]["norm"] == words[i]["norm"]:
            j += 1
        for k in range(i, j):
            drop.append((words[k]["start"], words[k]["end"]))
        i = j + 1
    return drop


def find_repeated_phrase_intervals(words, min_phrase=2, max_phrase=7):
    """Immediately-adjacent phrase repeats (false starts).
    'and then we went, and then we went to the store' -> drop the first phrase.
    """
    drop = []
    n = len(words)
    dropped_idx = set()

    for length in range(max_phrase, min_phrase - 1, -1):
        i = 0
        while i + 2 * length <= n:
            span_a = range(i, i + length)
            span_b = range(i + length, i + 2 * length)

            if any(k in dropped_idx for k in span_a) or any(k in dropped_idx for k in span_b):
                i += 1
                continue

            phrase_a = tuple(words[k]["norm"] for k in span_a)
            phrase_b = tuple(words[k]["norm"] for k in span_b)

            if phrase_a == phrase_b:
                for k in span_a:
                    drop.append((words[k]["start"], words[k]["end"]))
                    dropped_idx.add(k)
                i += length  # continue from the surviving copy
            else:
                i += 1
    return drop


_CONTENT_STOPWORDS = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself",
    "he", "him", "his", "she", "her", "hers", "it", "its",
    "we", "us", "our", "ours", "they", "them", "their",
    "the", "a", "an",
    "to", "of", "in", "on", "at", "by", "for", "with", "from",
    "about", "into", "up", "down", "out", "over", "under", "off",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "done",
    "have", "has", "had", "having",
    "and", "or", "but", "so", "if",
    "that", "this", "these", "those", "then", "than",
    "will", "would", "can", "could", "should", "may", "might", "must",
    "not", "no",
    "as", "just", "some", "any", "all",
    "here", "there",
    "look", "oh", "okay", "ok", "well",
}


def _content_tokens(text):
    return [t for t in normalize_text(text).split()
            if t and t not in _CONTENT_STOPWORDS and len(t) > 1]


def find_fuzzy_segment_repeats(segments):
    """Drop segment A when a high fraction of its content words also appears in a
    later segment within the look-ahead window. Keeps the final polished restatement."""
    if not USE_FUZZY_REPEAT_DETECTION:
        return []
    drop = []
    dropped = set()
    for i, seg in enumerate(segments):
        if i in dropped:
            continue
        a_words = _content_tokens(seg.get("text", ""))
        if len(a_words) < 2:
            continue
        set_a = set(a_words)
        for j in range(i + 1, len(segments)):
            gap = float(segments[j]["start"]) - float(seg["end"])
            if gap > FUZZY_LOOKAHEAD_SEC:
                break
            b_words = _content_tokens(segments[j].get("text", ""))
            if not b_words:
                continue
            inter = len(set_a & set(b_words))
            if inter / len(set_a) >= FUZZY_SEG_OVERLAP:
                drop.append((float(seg["start"]), float(seg["end"])))
                dropped.add(i)
                break
    return drop


def find_fuzzy_ngram_repeats(words):
    """Drop the earlier occurrence of any content n-gram (length >= FUZZY_NGRAM_MIN)
    that recurs within the look-ahead window."""
    if not USE_FUZZY_REPEAT_DETECTION:
        return []
    content_idx = [i for i, w in enumerate(words)
                   if w["norm"] not in _CONTENT_STOPWORDS and len(w["norm"]) > 1]
    n_c = len(content_idx)
    if n_c < FUZZY_NGRAM_MIN * 2:
        return []

    dropped_words = set()
    i = 0
    while i < n_c - FUZZY_NGRAM_MIN:
        best_L = 0
        for j in range(i + FUZZY_NGRAM_MIN, n_c):
            if words[content_idx[j]]["start"] - words[content_idx[i]]["end"] > FUZZY_LOOKAHEAD_SEC:
                break
            L = 0
            while (i + L < j and j + L < n_c
                   and words[content_idx[i + L]]["norm"] == words[content_idx[j + L]]["norm"]):
                L += 1
            if L >= FUZZY_NGRAM_MIN and L > best_L:
                best_L = L
        if best_L >= FUZZY_NGRAM_MIN:
            start_word = content_idx[i]
            end_word = content_idx[i + best_L - 1]
            for k in range(start_word, end_word + 1):
                dropped_words.add(k)
            i += best_L
        else:
            i += 1

    return [(words[k]["start"], words[k]["end"]) for k in sorted(dropped_words)]


def find_segment_prefix_restart(segments):
    """Drop the tail of segment A when the start of a later nearby segment B repeats it.
    Catches patterns like '...not here to tell you some general advice.' ->
    'not here to give you some general advice.' -> keep only B."""
    if not USE_FUZZY_REPEAT_DETECTION:
        return []
    drop = []
    for i in range(len(segments) - 1):
        a_seg = segments[i]
        a_raw = a_seg.get("words", []) or []
        if not a_raw:
            continue
        a_end = float(a_seg["end"])
        for j in range(i + 1, len(segments)):
            gap = float(segments[j]["start"]) - a_end
            if gap > FUZZY_LOOKAHEAD_SEC:
                break
            b_raw = segments[j].get("words", []) or []
            if not b_raw:
                continue

            a_content = []
            for idx, w in enumerate(a_raw):
                n = normalize_text(w.get("word", "").strip())
                if n and n not in _CONTENT_STOPWORDS and len(n) > 1:
                    a_content.append((idx, n))
            b_content = []
            for w in b_raw:
                n = normalize_text(w.get("word", "").strip())
                if n and n not in _CONTENT_STOPWORDS and len(n) > 1:
                    b_content.append(n)

            if len(b_content) < FUZZY_PREFIX_MIN_COMMON:
                continue

            found = None
            max_L = min(len(a_content), len(b_content))
            for L in range(max_L, FUZZY_PREFIX_MIN_COMMON - 1, -1):
                b_prefix = b_content[:L]
                for k in range(len(a_content) - L + 1):
                    a_chunk = [n for _, n in a_content[k:k + L]]
                    if a_chunk == b_prefix:
                        found = (k, L)
                        break
                if found:
                    break

            if not found:
                continue
            k, _L = found
            start_word_idx = a_content[k][0]
            try:
                start_time = float(a_raw[start_word_idx]["start"])
            except (KeyError, TypeError, ValueError):
                continue
            # Tail window is measured from the end of the LAST content word in A,
            # not the nominal segment end (whisper sometimes stretches trailing
            # filler words across long silences, which would otherwise mask a
            # tail-restart as mid-segment).
            try:
                last_content_raw_idx = a_content[-1][0]
                a_speech_end = float(a_raw[last_content_raw_idx]["end"])
            except (KeyError, TypeError, ValueError, IndexError):
                a_speech_end = a_end
            if a_speech_end - start_time > FUZZY_PREFIX_TAIL_SEC:
                continue
            if a_end > start_time:
                drop.append((start_time, a_end))
            break
    return drop


def find_repeated_sentence_intervals(segments):
    """Fully duplicated sentences (same normalized text) -> keep only the last."""
    last_index = {}
    for i, seg in enumerate(segments):
        norm = normalize_text(seg.get("text", ""))
        if norm:
            last_index[norm] = i
    drop = []
    for i, seg in enumerate(segments):
        norm = normalize_text(seg.get("text", ""))
        if norm and last_index[norm] != i:
            drop.append((float(seg["start"]), float(seg["end"])))
    return drop


# ---------------- INTERVAL MATH ----------------

def merge_intervals(intervals):
    if not intervals:
        return []
    sorted_iv = sorted(intervals)
    merged = [list(sorted_iv[0])]
    for s, e in sorted_iv[1:]:
        if s <= merged[-1][1] + 0.01:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def subtract_intervals(keep_start, keep_end, remove):
    result = [(keep_start, keep_end)]
    for rs, re_ in sorted(remove):
        new = []
        for s, e in result:
            if re_ <= s or rs >= e:
                new.append((s, e))
                continue
            if rs > s:
                new.append((s, min(e, rs)))
            if re_ < e:
                new.append((max(s, re_), e))
        result = [(s, e) for s, e in new if e - s > 0.01]
    return result


def find_llm_repeated_intervals(words):
    """Use an LLM to detect false starts and rephrased repeats on the word-level transcript.
    Returns time intervals to drop. The LLM returns inclusive [start_idx, end_idx] word pairs."""
    if not USE_LLM_REPEAT_DETECTION or not words:
        return []
    try:
        import anthropic
    except ImportError:
        print("anthropic package not installed -> skipping llm repeat detection")
        return []
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set -> skipping llm repeat detection")
        return []

    client = anthropic.Anthropic()
    transcript = "\n".join(f"{i}\t{w['raw']}" for i, w in enumerate(words))
    prompt = (
        "You are cleaning a word-level transcription of a spoken-word short-form video.\n"
        "Each line is: <word_index>\\t<word>.\n\n"
        "Your task: identify contiguous word-index ranges that are FALSE STARTS, REPHRASES, "
        "or DUPLICATE THOUGHTS. The speaker often restarts a sentence, refining the wording "
        "each attempt — we want to keep ONLY the final polished version and drop every earlier attempt.\n\n"
        "Rules:\n"
        "- If a later span rephrases / repeats / refines an earlier span, drop the EARLIER span.\n"
        "- Partial-sentence drops are fine — only remove the portion that is a restart.\n"
        "- Do NOT remove content that adds new information.\n"
        "- Do NOT remove filler words — another system handles those.\n"
        "- Return a JSON array of [start_idx, end_idx] pairs (both inclusive).\n"
        "- Output ONLY the JSON array, nothing else. If nothing to drop, return [].\n\n"
        "Transcript:\n" + transcript
    )

    resp = client.messages.create(
        model=LLM_REPEAT_MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip()
    m = re.search(r"\[[\s\S]*\]", text)
    if not m:
        print("WARN: LLM returned no JSON array -> skipping repeat detection")
        return []
    try:
        pairs = json.loads(m.group(0))
    except json.JSONDecodeError:
        print("WARN: LLM returned invalid JSON -> skipping repeat detection")
        return []

    drop = []
    for pair in pairs:
        try:
            a, b = int(pair[0]), int(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        if a < 0 or b >= len(words) or a > b:
            continue
        drop.append((words[a]["start"], words[b]["end"]))
    return drop


def build_keep_intervals(video_path: Path, segments, extra_drops=None):
    duration = get_duration(video_path)
    silences = detect_silences(video_path, SILENCE_NOISE_DB, SILENCE_MIN_DURATION)

    words = flatten_words(segments)

    fillers = find_filler_intervals(words)
    word_repeats = find_repeated_word_intervals(words)
    phrase_repeats = find_repeated_phrase_intervals(words)
    sentence_repeats = find_repeated_sentence_intervals(segments)
    fuzzy_seg = find_fuzzy_segment_repeats(segments)
    fuzzy_ngram = find_fuzzy_ngram_repeats(words)
    prefix_restart = find_segment_prefix_restart(segments)
    llm_repeats = find_llm_repeated_intervals(words)
    manual_drops = list(MANUAL_DROPS.get(video_path.stem, []))
    if extra_drops:
        manual_drops = manual_drops + list(extra_drops)

    print(f"  silences:          {len(silences)}")
    print(f"  filler words:      {len(fillers)}")
    print(f"  repeated words:    {len(word_repeats)}")
    print(f"  repeated phrases:  {len(phrase_repeats)}")
    print(f"  repeated sentences:{len(sentence_repeats)}")
    print(f"  fuzzy segments:    {len(fuzzy_seg)}")
    print(f"  fuzzy n-grams:     {len(fuzzy_ngram)}")
    print(f"  prefix restarts:   {len(prefix_restart)}")
    print(f"  LLM repeats:       {len(llm_repeats)}")
    print(f"  manual drops:      {len(manual_drops)}")

    all_drops = (silences + fillers + word_repeats + phrase_repeats
                 + sentence_repeats + fuzzy_seg + fuzzy_ngram
                 + prefix_restart + llm_repeats + manual_drops)

    # Pad inward so we don't chop off the very edge of a kept word
    padded = []
    for s, e in all_drops:
        if e - s > 2 * EDGE_PAD:
            padded.append((s + EDGE_PAD, e - EDGE_PAD))
        else:
            padded.append((s, e))

    merged = merge_intervals(padded)
    keep = subtract_intervals(0.0, duration, merged)
    filtered = [(s, e) for s, e in keep if e - s >= MIN_KEEP_DURATION]
    dropped_tiny = len(keep) - len(filtered)
    if dropped_tiny:
        print(f"  dropped tiny keeps: {dropped_tiny} (< {MIN_KEEP_DURATION}s)")
    return filtered


# ---------------- SUBTITLE REBUILDING ----------------

def remap_words_to_new_timeline(words, keep_intervals):
    """After cutting, old timestamps are wrong. Rebuild them on the new timeline."""
    remapped = []
    # Precompute cumulative offsets
    offsets = []
    offset = 0.0
    for s, e in keep_intervals:
        offsets.append(offset)
        offset += e - s

    for w in words:
        mid = (w["start"] + w["end"]) / 2
        for idx, (s, e) in enumerate(keep_intervals):
            if s <= mid <= e:
                new_start = offsets[idx] + max(0.0, w["start"] - s)
                new_end = offsets[idx] + min(e - s, w["end"] - s)
                if new_end > new_start:
                    remapped.append({
                        "raw": w["raw"],
                        "start": new_start,
                        "end": new_end,
                    })
                break
    return remapped


def group_words_into_subtitles(words,
                                max_chars=SUB_MAX_CHARS,
                                max_duration=SUB_MAX_DURATION,
                                max_gap=SUB_MAX_GAP):
    if not words:
        return []
    lines = []
    current = {"start": words[0]["start"], "end": words[0]["end"], "text": words[0]["raw"]}
    for w in words[1:]:
        candidate = (current["text"] + " " + w["raw"]).strip()
        gap = w["start"] - current["end"]
        dur = w["end"] - current["start"]
        if (len(candidate) <= max_chars
                and dur <= max_duration
                and gap <= max_gap):
            current["text"] = candidate
            current["end"] = w["end"]
        else:
            lines.append(current)
            current = {"start": w["start"], "end": w["end"], "text": w["raw"]}
    lines.append(current)
    return lines


def write_srt(lines, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for i, ln in enumerate(lines, start=1):
            f.write(f"{i}\n")
            f.write(f"{sec_to_srt_time(ln['start'])} --> {sec_to_srt_time(ln['end'])}\n")
            f.write(ln["text"].strip() + "\n\n")


# ---------------- GRAMMAR CORRECTION ----------------

def grammar_correct_lines(lines):
    """Fix grammar / punctuation / capitalization on subtitle lines.
    Keeps meaning and line count intact. Times are NOT touched."""
    if not USE_GRAMMAR_CORRECTION or not lines:
        return lines
    try:
        import anthropic
    except ImportError:
        print("anthropic package not installed -> skipping grammar fix")
        return lines
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set -> skipping grammar fix")
        return lines

    client = anthropic.Anthropic()
    numbered = "\n".join(f"{i + 1}. {ln['text']}" for i, ln in enumerate(lines))
    prompt = (
        "You are fixing spoken-word subtitle lines for a short-form video.\n"
        "Rules:\n"
        "- Fix grammar, punctuation, and capitalization only.\n"
        "- Do NOT rewrite, reorder, paraphrase, or translate.\n"
        "- Do NOT add or drop content words. Contractions are OK.\n"
        "- Return EXACTLY the same number of lines, in the same order,\n"
        "  each prefixed with its original number (e.g. '3. ...').\n"
        "- Output only the numbered lines, nothing else.\n\n"
        f"{numbered}"
    )

    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=4000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = resp.content[0].text.strip()

    corrected = []
    for ln in text.splitlines():
        m = re.match(r"^\s*\d+[\.\)]\s*(.*)$", ln)
        if m:
            corrected.append(m.group(1).strip())

    if len(corrected) != len(lines):
        print(f"WARN: grammar returned {len(corrected)} lines vs {len(lines)} expected -> keeping originals")
        return lines

    out = []
    for ln, new_text in zip(lines, corrected):
        out.append({**ln, "text": new_text if new_text else ln["text"]})
    return out


# ---------------- RENDER ----------------

def build_concat_filter(intervals):
    parts = []
    refs = []
    for i, (s, e) in enumerate(intervals):
        parts.append(f"[0:v]trim=start={s}:end={e},setpts=PTS-STARTPTS[v{i}]")
        parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")
        refs.append(f"[v{i}][a{i}]")
    parts.append(f"{''.join(refs)}concat=n={len(intervals)}:v=1:a=1[vout][aout]")
    return ";".join(parts)


def build_audio_concat_filter(intervals):
    parts = []
    refs = []
    for i, (s, e) in enumerate(intervals):
        parts.append(f"[0:a]atrim=start={s}:end={e},asetpts=PTS-STARTPTS[a{i}]")
        refs.append(f"[a{i}]")
    parts.append(f"{''.join(refs)}concat=n={len(intervals)}:v=0:a=1[aout]")
    return ";".join(parts)


def render_audio_only(video_path: Path, intervals, output_audio: Path):
    """Fast audio-only cut for the verification pass — no video encoding."""
    run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-filter_complex", build_audio_concat_filter(intervals),
        "-map", "[aout]",
        "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(output_audio),
    ])


def render_video(video_path: Path, intervals, output_path: Path):
    filter_complex = build_concat_filter(intervals)
    temp_cut = OUTPUT_DIR / f"{video_path.stem}_cut.mp4"

    run([
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k",
        str(temp_cut),
    ])

    if VERTICAL_OUTPUT:
        run([
            "ffmpeg", "-y",
            "-i", str(temp_cut),
            "-vf", "scale=-2:1920,crop=1080:1920,format=yuv420p",
            "-color_range", "tv",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-movflags", "+faststart",
            "-c:a", "copy",
            str(output_path),
        ])
    else:
        run(["cp", str(temp_cut), str(output_path)])


# ---------------- VERIFICATION PASS ----------------

def find_repeat_drops(segments):
    """Run every repeat/false-start detector and return their dropped intervals."""
    words = flatten_words(segments)
    return (
        find_repeated_word_intervals(words)
        + find_repeated_phrase_intervals(words)
        + find_repeated_sentence_intervals(segments)
        + find_fuzzy_segment_repeats(segments)
        + find_fuzzy_ngram_repeats(words)
        + find_segment_prefix_restart(segments)
        + find_llm_repeated_intervals(words)
    )


def map_final_drops_to_original(final_drops, keep_intervals):
    """Translate drops expressed on the cut/final timeline back to the original
    video timeline by splitting each final-range across the kept segments it overlaps."""
    orig_drops = []
    for fs, fe in final_drops:
        offset = 0.0
        for ks, ke in keep_intervals:
            dur = ke - ks
            isect_s = max(fs, offset)
            isect_e = min(fe, offset + dur)
            if isect_e > isect_s:
                orig_drops.append((ks + (isect_s - offset), ks + (isect_e - offset)))
            offset += dur
    return orig_drops


def run_verification_pass(video_path: Path, segments):
    """Cut audio with provisional intervals, re-transcribe, and return any
    additional original-timeline drops the detectors find on the fresh transcript."""
    provisional = build_keep_intervals(video_path, segments)
    if not provisional:
        return []

    audio_path = OUTPUT_DIR / f"{video_path.stem}_verify.wav"
    json_path = OUTPUT_DIR / f"{video_path.stem}_verify.json"
    print(f"Verification pass: cutting audio -> {audio_path}")
    render_audio_only(video_path, provisional, audio_path)

    # Always re-run whisper on the fresh cut
    if json_path.exists():
        json_path.unlink()
    stale = OUTPUT_DIR / f"{audio_path.stem}.json"
    if stale.exists():
        stale.unlink()
    run([
        WHISPER_BIN, str(audio_path),
        "--model", WHISPER_MODEL,
        "--language", WHISPER_LANGUAGE,
        "--word_timestamps", "True",
        "--output_format", "json",
        "--output_dir", str(OUTPUT_DIR),
    ])
    if stale.exists():
        stale.replace(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        verify_segs = json.load(f)["segments"]

    final_drops = find_repeat_drops(verify_segs)
    if not final_drops:
        print("Verification pass: no additional repeats found")
        return []
    orig_drops = map_final_drops_to_original(final_drops, provisional)
    print(f"Verification pass: injected {len(orig_drops)} auto-detected drops")
    return orig_drops


# ---------------- MAIN ----------------

def main():
    videos = (
        list(INPUT_DIR.glob("*.mp4"))
        + list(INPUT_DIR.glob("*.mov"))
        + list(INPUT_DIR.glob("*.MOV"))
    )
    if not videos:
        print("No videos found in input/")
        return

    for video_path in videos:
        print(f"\nProcessing: {video_path.name}")

        segments = transcribe_video(video_path)

        extra_drops = []
        if USE_VERIFICATION_PASS:
            extra_drops = run_verification_pass(video_path, segments)

        keep_intervals = build_keep_intervals(video_path, segments, extra_drops=extra_drops)
        total_kept = sum(e - s for s, e in keep_intervals)
        print(f"Speech intervals: {len(keep_intervals)}  kept: {total_kept:.2f}s")

        # Provisional SRT against the new timeline — regenerated below if enabled
        words = flatten_words(segments)
        remapped = remap_words_to_new_timeline(words, keep_intervals)
        sub_lines = group_words_into_subtitles(remapped)
        sub_lines = grammar_correct_lines(sub_lines)

        srt_path = OUTPUT_DIR / f"{video_path.stem}_final.srt"
        write_srt(sub_lines, srt_path)
        print(f"SRT:  {srt_path}")

        output_path = OUTPUT_DIR / f"{video_path.stem}_final.mp4"
        render_video(video_path, keep_intervals, output_path)
        print(f"Done: {output_path}")

        if REGENERATE_SRT_FROM_FINAL:
            regenerate_srt_from_final(output_path, srt_path)


def regenerate_srt_from_final(final_video: Path, srt_path: Path):
    """Re-transcribe the rendered final video and overwrite its SRT on the
    new timeline. Avoids captioning holes when original word timings landed
    inside a dropped region."""
    json_path = OUTPUT_DIR / f"{final_video.stem}_retranscribe.json"
    run([
        WHISPER_BIN,
        str(final_video),
        "--model", WHISPER_MODEL,
        "--language", WHISPER_LANGUAGE,
        "--word_timestamps", "True",
        "--output_format", "json",
        "--output_dir", str(OUTPUT_DIR),
    ])
    produced = OUTPUT_DIR / f"{final_video.stem}.json"
    if produced.exists():
        produced.replace(json_path)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    words = flatten_words(data["segments"])
    # Words are already on the final timeline — no remap needed
    lines = group_words_into_subtitles(
        [{"raw": w["raw"], "start": w["start"], "end": w["end"]} for w in words]
    )
    lines = grammar_correct_lines(lines)
    write_srt(lines, srt_path)
    print(f"SRT (regenerated): {srt_path}")


if __name__ == "__main__":
    main()
    