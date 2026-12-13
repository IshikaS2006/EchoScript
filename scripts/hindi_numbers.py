#!/usr/bin/env python3
"""Hindi number words -> digits (Josh Q2a, and the Q1g fix).

normalize_numbers(text, min_value=0, fuzzy=False) -> (new_text, changes)

What it does
- reads runs of number words ("तीन सौ चौवन") and writes the digits ("354")
- leaves idioms and look-alikes alone (see RULES below)
- changes is a list of (original words, digits) so every edit can be inspected

RULES (each one is a judgement call, written down on purpose)
1. Two or more single-digit words in a row ("दो चार बातें", "तीन चार दिन") are an
   approximate-count idiom, so they stay as words. This also leaves digit-by-digit
   phone numbers as words.
2. The same number twice in a row ("दो दो", "एक एक करके") is distributive, so it stays.
3. A lone "एक" stays. Usually it means "a" ("एक बार", "एक दूसरे"), not the number 1.
4. A hyphenated idiom whose parts are all number words ("दो-चार") stays.
5. Two bigger numbers in a row ("ग्यारह पैंतीस") become two numbers ("11 35"), e.g. a time.
6. "सो" counts as "सौ" only straight after a number word ("बारा सो" = 1200).
7. Words that look like numbers but are common words are NOT in the table:
   अरब (Arab), तेरा (yours).
8. min_value: numbers below it are left as words (min_value=10 keeps "दो", "सात" ...).
9. fuzzy=True also accepts a misspelt number word (one letter off, 4+ letters long)
   but only right next to a confirmed number word.

Known limits: no decimals or fractions (डेढ़, ढाई, साढ़े), no ordinals (तीसरा),
no "और" inside a number, "दो" can also be the verb "give" (cannot be told apart here).

Run `python scripts/hindi_numbers.py` to execute the self-test.
"""
from __future__ import annotations

import re
import unicodedata


def key(tok: str) -> str:
    """Spelling-insensitive form: NFC, no nukta, chandrabindu -> anusvara."""
    t = unicodedata.normalize("NFC", tok)
    t = t.replace("\u093c", "").replace("\u0901", "\u0902")
    return t.replace("\u200d", "").replace("\u200c", "")


_UNITS = {
    0: ["शून्य"], 1: ["एक"], 2: ["दो"], 3: ["तीन"], 4: ["चार"], 5: ["पांच", "पाँच"],
    6: ["छह", "छः", "छे", "छै"], 7: ["सात"], 8: ["आठ"], 9: ["नौ"], 10: ["दस"],
    11: ["ग्यारह", "ग्यारा"], 12: ["बारह", "बारा"], 13: ["तेरह"], 14: ["चौदह"],
    15: ["पंद्रह", "पन्द्रह", "पंदरह", "पंद्रा"], 16: ["सोलह"], 17: ["सत्रह", "सतरह"],
    18: ["अठारह", "अट्ठारह", "अठारा"], 19: ["उन्नीस", "उनीस"], 20: ["बीस"],
    21: ["इक्कीस", "इकीस"], 22: ["बाईस", "बाइस"], 23: ["तेईस", "तेइस"], 24: ["चौबीस"],
    25: ["पच्चीस", "पचीस"], 26: ["छब्बीस", "छबीस"],
    27: ["सत्ताईस", "सताईस", "सत्ताइस"], 28: ["अट्ठाईस", "अठाईस", "अट्ठाइस", "अठाइस"],
    29: ["उनतीस", "उन्तीस", "उन्नतीस", "उन्नतिस", "उनत्तीस"], 30: ["तीस"],
    31: ["इकतीस", "इकत्तीस"], 32: ["बत्तीस"], 33: ["तैंतीस", "तेंतीस", "तैतीस"],
    34: ["चौंतीस", "चौतीस"], 35: ["पैंतीस", "पैतीस"], 36: ["छत्तीस", "छतीस"],
    37: ["सैंतीस", "सैतीस"], 38: ["अड़तीस"], 39: ["उनतालीस", "उन्तालीस", "उनचालीस"],
    40: ["चालीस"], 41: ["इकतालीस"], 42: ["बयालीस"],
    43: ["तैंतालीस", "तेंतालीस", "तैतालीस"], 44: ["चौंतालीस", "चौवालीस", "चवालीस", "चौतालीस"],
    45: ["पैंतालीस", "पैतालीस"], 46: ["छियालीस", "छयालीस"], 47: ["सैंतालीस", "सैतालीस"],
    48: ["अड़तालीस"], 49: ["उनचास", "उन्चास"], 50: ["पचास"], 51: ["इक्यावन"], 52: ["बावन"],
    53: ["तिरपन", "तिरेपन"], 54: ["चौवन", "चौअन", "चौंवन"], 55: ["पचपन"], 56: ["छप्पन"],
    57: ["सत्तावन"], 58: ["अट्ठावन", "अठावन"], 59: ["उनसठ"], 60: ["साठ"], 61: ["इकसठ"],
    62: ["बासठ"], 63: ["तिरसठ", "तिरेसठ"], 64: ["चौंसठ", "चौसठ"], 65: ["पैंसठ", "पैसठ"],
    66: ["छियासठ", "छयासठ"], 67: ["सड़सठ", "सरसठ"], 68: ["अड़सठ"], 69: ["उनहत्तर", "उन्हत्तर"],
    70: ["सत्तर"], 71: ["इकहत्तर"], 72: ["बहत्तर"], 73: ["तिहत्तर"], 74: ["चौहत्तर"],
    75: ["पचहत्तर"], 76: ["छिहत्तर"], 77: ["सतहत्तर"], 78: ["अठहत्तर"],
    79: ["उन्यासी", "उनासी", "उन्नासी"], 80: ["अस्सी"], 81: ["इक्यासी"], 82: ["बयासी"],
    83: ["तिरासी"], 84: ["चौरासी"], 85: ["पचासी"], 86: ["छियासी"], 87: ["सत्तासी"],
    88: ["अट्ठासी", "अठासी"], 89: ["नवासी"], 90: ["नब्बे"], 91: ["इक्यानवे", "इक्यानबे"],
    92: ["बानवे", "बानबे"], 93: ["तिरानवे"], 94: ["चौरानवे"], 95: ["पचानवे"],
    96: ["छियानवे"], 97: ["सत्तानवे"], 98: ["अट्ठानवे", "अठानवे"], 99: ["निन्यानवे", "निन्यानबे"],
}
_MULT = {100: ["सौ"], 1000: ["हज़ार", "हजार", "हाजार"], 100000: ["लाख"], 10000000: ["करोड़", "करोड"]}

UNIT: dict[str, int] = {}
for _v, _ws in _UNITS.items():
    for _w in _ws:
        _k = key(_w)
        assert UNIT.get(_k, _v) == _v, ("clash", _w)
        UNIT[_k] = _v
MULT: dict[str, int] = {key(w): v for v, ws in _MULT.items() for w in ws}
NUM = {**UNIT, **MULT}

_PUNCT = ",.।॥!?;:\"'“”‘’()[]"
_PUNCT_RE = re.compile(r"^([%s]*)(.*?)([%s]*)$" % (re.escape(_PUNCT), re.escape(_PUNCT)))


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _fuzzy_lookup(k: str):
    if len(k) < 4:
        return None
    limit = 2 if len(k) >= 8 else 1
    best, hits = None, []
    for w, v in NUM.items():
        if abs(len(w) - len(k)) > limit or len(w) < 4:
            continue
        d = _lev(k, w)
        if d <= limit:
            hits.append((d, w, v))
    if not hits:
        return None
    hits.sort()
    if len(hits) > 1 and hits[0][0] == hits[1][0] and hits[0][2] != hits[1][2]:
        return None  # ambiguous
    w = hits[0][1]
    return ("unit", UNIT[w]) if w in UNIT else ("mult", MULT[w])


def _parse_run(run):
    """run: list of (kind, value). Returns [(start, end, value)] for each number in the run."""
    segs, i, n = [], 0, len(run)
    while i < n:
        s, total, cur, last, last_big = i, 0, 0, "start", None
        while i < n:
            kind, v = run[i]
            if kind == "unit":
                if last == "unit":
                    break
                cur += v
                last = "unit"
            elif v == 100:
                if last == "m100" or cur >= 100:
                    break
                cur = (cur if cur else 1) * 100
                last = "m100"
            else:
                if last_big is not None and v >= last_big:
                    break
                total += (cur if cur else 1) * v
                cur, last, last_big = 0, "mbig", v
            i += 1
        if i == s:
            i += 1
        segs.append((s, i, total + cur))
    return segs


def normalize_numbers(text: str, min_value: int = 0, fuzzy: bool = False):
    toks = text.split()
    info = []  # [pre, core, post, kind, value]
    for t in toks:
        pre, core, post = _PUNCT_RE.match(t).groups()
        kind = val = None
        if "-" in core and all(p and key(p) in NUM for p in core.split("-")):
            kind = "idiom"
        else:
            k = key(core)
            if k in UNIT:
                kind, val = "unit", UNIT[k]
            elif k in MULT:
                kind, val = "mult", MULT[k]
        info.append([pre, core, post, kind, val])
    for i, it in enumerate(info):  # rule 6: 'सो' after a number word
        if it[3] is None and key(it[1]) == "सो" and i > 0 and info[i - 1][3] == "unit":
            it[3], it[4] = "mult", 100
    if fuzzy:  # rule 9
        confirmed = [it[3] in ("unit", "mult") for it in info]
        for i, it in enumerate(info):
            if it[3] is None and ((i > 0 and confirmed[i - 1]) or (i + 1 < len(info) and confirmed[i + 1])):
                hit = _fuzzy_lookup(key(it[1]))
                if hit:
                    it[3], it[4] = hit

    out, changes, i, n = [], [], 0, len(info)
    while i < n:
        if info[i][3] not in ("unit", "mult"):
            out.append(toks[i])
            i += 1
            continue
        j = i
        while j < n and info[j][3] in ("unit", "mult"):
            j += 1
        run = [(info[k][3], info[k][4]) for k in range(i, j)]
        segs = _parse_run(run)
        keep = [False] * len(segs)
        if len(segs) >= 2 and all(e - s == 1 and run[s][0] == "unit" and v < 10 for s, e, v in segs):
            keep = [True] * len(segs)                                   # rule 1
        for a in range(len(segs) - 1):
            if segs[a][2] == segs[a + 1][2]:
                keep[a] = keep[a + 1] = True                            # rule 2
        for a, (s, e, v) in enumerate(segs):
            if e - s == 1 and key(info[i + s][1]) == "एक":
                keep[a] = True                                          # rule 3
            if v < min_value:
                keep[a] = True                                          # rule 8
        for a, (s, e, v) in enumerate(segs):
            if keep[a]:
                out.extend(toks[i + s:i + e])
            else:
                first, last = info[i + s], info[i + e - 1]
                out.append(f"{first[0]}{v}{last[2]}")
                changes.append((" ".join(info[i + k][1] for k in range(s, e)), str(v)))
        i = j
    return " ".join(out), changes


def merge_digit_groups(text: str) -> str:
    """Scoring helper for references: '330 000' -> '330000', '6 000' -> '6000' ('11 35' stays)."""
    return re.sub(r"\b(\d{1,3})((?: \d{3})+)\b", lambda m: m.group(1) + m.group(2).replace(" ", ""), text)


def _selftest():
    missing = sorted(set(range(100)) - set(UNIT.values()))
    assert not missing, f"no spelling for: {missing}"
    cases = [
        ("दो", "2"), ("दस", "10"), ("सौ", "100"),
        ("तीन सौ चौवन", "354"), ("पच्चीस", "25"), ("एक हज़ार", "1000"), ("एक हजार", "1000"),
        ("दो-चार बातें", "दो-चार बातें"), ("दो चार बातें", "दो चार बातें"), ("तीन चार दिन", "तीन चार दिन"),
        ("उन्नीस सौ पचास में", "1950 में"), ("तीन लाख तीस हजार लोग", "330000 लोग"),
        ("दो हज़ार तीन सौ चौवन", "2354"), ("ग्यारह पैंतीस बजे", "11 35 बजे"),
        ("एक दूसरे के साथ", "एक दूसरे के साथ"), ("एक बार आया", "एक बार आया"),
        ("मैं सात बजे आया", "मैं 7 बजे आया"), ("बारा सो", "1200"), ("तीन सो", "300"), ("सो गया", "सो गया"),
        ("पांच और छः", "5 और 6"), ("बीस साल।", "20 साल।"), ("दो,", "2,"),
        ("दो दो करके", "दो दो करके"), ("एक एक करके", "एक एक करके"),
        ("अरब शहर", "अरब शहर"), ("तेरा नाम", "तेरा नाम"), ("दोनों आए", "दोनों आए"),
        ("एक सौ पचास और दो सौ", "150 और 200"),
    ]
    bad = [(a, normalize_numbers(a)[0], b) for a, b in cases if normalize_numbers(a)[0] != b]
    assert not bad, bad
    assert normalize_numbers("दो बच्चे बीस साल", min_value=10)[0] == "दो बच्चे 20 साल"
    assert normalize_numbers("तीन लाक तीस हजार", fuzzy=False)[0] != "330000"
    assert merge_digit_groups("330 000 लोग 6 000 11 35") == "330000 लोग 6000 11 35"
    print(f"self-test passed: {len(cases) + 3} checks, all 100 values 0-99 have a spelling")


if __name__ == "__main__":
    _selftest()
