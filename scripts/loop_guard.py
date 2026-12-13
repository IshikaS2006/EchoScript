#!/usr/bin/env python3
"""Loop guard: cut decoder loops ('जी जी जी जी ...', 'दो पर दो पर ...') down to a sane length.

Idea in simple words
- Real speech repeats words a few times ('जी जी जी जी'), a stuck decoder repeats them 70-140 times.
- For each repeat unit of 1 to 4 words, we measure the longest repeat that appears in the TRAINING
  references (never the test data). Anything longer than that is cut back to that length.
- Nothing is removed if the output never repeats more than the references ever do.

collapse_repeats(text, caps) -> new text
max_repeat_caps(texts)       -> {unit length: longest repeat seen in texts}

Run `python scripts/loop_guard.py` for the self-test.
"""
from __future__ import annotations


def max_repeat_caps(texts, max_n: int = 4) -> dict:
    caps = {n: 1 for n in range(1, max_n + 1)}
    for t in texts:
        w = t.split()
        for n in range(1, max_n + 1):
            for i in range(len(w) - n + 1):
                g, r = w[i:i + n], 1
                while w[i + r * n:i + (r + 1) * n] == g:
                    r += 1
                if r > caps[n]:
                    caps[n] = r
    return caps


def collapse_repeats(text: str, caps: dict) -> str:
    w = text.split()
    for _ in range(5):
        changed = False
        for n in sorted(caps):
            cap, out, i = caps[n], [], 0
            while i < len(w):
                g = w[i:i + n]
                if len(g) == n:
                    r = 1
                    while w[i + r * n:i + (r + 1) * n] == g:
                        r += 1
                    if r > cap:
                        out.extend(g * cap)
                        i += r * n
                        changed = True
                        continue
                out.append(w[i])
                i += 1
            w = out
        if not changed:
            break
    return " ".join(w)


def _selftest():
    # caps as measured from references that contain a real run of 9 'जी': a run of one word is also a run of pairs
    caps = max_repeat_caps(["जी " * 9 + "मतलब", "दो पर दो पर दो पर दो पर है"])
    assert caps == {1: 9, 2: 4, 3: 3, 4: 2}, caps
    assert collapse_repeats("जी " * 5 + "मतलब", caps) == "जी जी जी जी जी मतलब"              # real run kept
    assert collapse_repeats(("जी " * 136).strip(), caps) == " ".join(["जी"] * 9)             # loop cut
    assert collapse_repeats("था " + "दो पर " * 30 + "है", caps) == "था " + "दो पर " * 4 + "है"  # pair loop cut
    assert collapse_repeats("मैं घर जा रहा हूं", caps) == "मैं घर जा रहा हूं"                 # nothing to cut
    print("self-test passed: 5 checks")


if __name__ == "__main__":
    _selftest()
