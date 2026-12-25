"""
gate1.py — The Puddle Times
Gate 1: Full-Slate Story Selection + LinUCB Contextual Bandit Feedback

Shows the entire Top-10 slate at once so you can compare all candidates before
committing to your 5 picks:
  - `1 3 5 6 8`  Select stories for today's video (y: +1.0 RL)
  - `x 4 9`      Flag bad fits / noise (x: -1.0 RL)
  - `v 6`        Inspect story #6 in detail (lead, content preview, URL, breakdown)
  - `q`          Quit without saving

Unflagged, unpicked stories are automatically logged as `n` (-0.15 RL: good
story, just skipped today). Updates feedback.json and writes shortlist.json.
"""

import json
import os
import re
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

from scorer import (
    append_prototype,
    load_bandit_state,
    load_prototype_memory,
    update_bandit_state,
)

CANDIDATES_FILE = Path("candidates.json")
FEEDBACK_FILE = Path("feedback.json")
TOP_N_TO_REVIEW = 10

REWARD_MAP = {
    "y": 1.0,
    "n": -0.15,
    "x": -1.0,
}

SCALE_BADGES = {
    "planetary_ripple": "🌍 Planetary",
    "structural_precedent": "⚖️  Precedent",
    "acute_mass_toll": "🚨 Mass Toll",
}


def _clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def _hr(char: str = "─", width: int = 76) -> None:
    print(char * width)


def _wrap(text: str, indent: int = 6, width: int = 76) -> str:
    return textwrap.fill(
        text,
        width=width,
        initial_indent=" " * indent,
        subsequent_indent=" " * indent,
    )


def _color(text: str, code: str) -> str:
    codes = {
        "green": "\033[92m",
        "red": "\033[91m",
        "yellow": "\033[93m",
        "cyan": "\033[96m",
        "bold": "\033[1m",
        "dim": "\033[2m",
        "reset": "\033[0m",
    }
    return f"{codes.get(code, '')}{text}{codes['reset']}"


def load_feedback_store() -> dict:
    if FEEDBACK_FILE.exists():
        try:
            data = json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
            if "bandit" not in data:
                data["bandit"] = load_bandit_state(FEEDBACK_FILE)
            if "prototypes" not in data:
                data["prototypes"] = load_prototype_memory(FEEDBACK_FILE)
            return data
        except Exception:
            pass
    return {
        "feedback": [],
        "approved_sessions": [],
        "bandit": load_bandit_state(FEEDBACK_FILE),
        "prototypes": load_prototype_memory(FEEDBACK_FILE),
    }


MAX_FEEDBACK_HISTORY = 500
MAX_SESSION_HISTORY = 100


def save_feedback_store(store: dict) -> None:
    if isinstance(store.get("feedback"), list) and len(store["feedback"]) > MAX_FEEDBACK_HISTORY:
        store["feedback"] = store["feedback"][-MAX_FEEDBACK_HISTORY:]
    if isinstance(store.get("approved_sessions"), list) and len(store["approved_sessions"]) > MAX_SESSION_HISTORY:
        store["approved_sessions"] = store["approved_sessions"][-MAX_SESSION_HISTORY:]
    FEEDBACK_FILE.write_text(
        json.dumps(store, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def append_feedback(
    store: dict,
    article: dict,
    decision: str,
    feedback_text: str = "",
) -> None:
    reward = REWARD_MAP[decision]
    features = article.get("bandit_features") or []

    store["feedback"].append({
        "title": article["title"],
        "url": article.get("canonical_url") or article.get("url", ""),
        "source": article.get("source_name", ""),
        "pillar": article.get("pillar", ""),
        "scale_mode": article.get("scale_mode", ""),
        "score": article.get("score", 0),
        "decision": decision,
        "approved": decision == "y",
        "reward": reward,
        "features": features,
        "score_breakdown": article.get("score_breakdown", {}),
        "feedback": feedback_text.strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    })

    if features:
        store["bandit"] = update_bandit_state(
            store.get("bandit") or load_bandit_state(FEEDBACK_FILE),
            features,
            reward,
        )

    if decision in ("y", "x"):
        proto_text = f"{article['title']}. {article.get('lead_summary', '')}"
        if feedback_text.strip():
            proto_text = f"{proto_text} ({feedback_text.strip()})"
        store["prototypes"] = append_prototype(
            store.get("prototypes") or {"pos": [], "neg": []},
            decision,
            proto_text,
        )


def display_slate(candidates: list[dict], generated_at: str, n_rl: int, bad_fits: set[int]) -> None:
    _clear()
    _hr("═")
    print(
        _color("  🌊 THE PUDDLE TIMES — Gate 1: Full-Slate Selection", "bold")
        + _color(f"   (RL decisions: {n_rl})", "cyan")
    )
    print(_color(f"  Generated: {generated_at}   |   Showing {len(candidates)} stories", "dim"))
    _hr("═")
    print()

    for idx, art in enumerate(candidates, 1):
        score = art.get("score", 0)
        sc_col = "green" if score >= 65 else "yellow" if score >= 45 else "red"
        flag = _color(" [x BAD FIT]", "red") if idx in bad_fits else ""

        pillar_label = art.get("pillar_label", art.get("pillar", "General"))
        scale_label = SCALE_BADGES.get(art.get("scale_mode", ""), art.get("scale_mode", ""))
        alts = len(art.get("alternate_sources") or [])
        alt_str = f" (+{alts} alt)" if alts else ""

        print(
            _color(f"  {idx:>2}. ", "bold")
            + _color(f"[{score:>2}/100]", sc_col)
            + f"  {_color(art['title'], 'bold')}{flag}"
        )
        print(
            _color("      ", "dim")
            + f"{art.get('source_name', 'Unknown')}{alt_str}  |  "
            + _color(pillar_label, "cyan")
            + f"  |  {scale_label}"
        )
        lead = art.get("lead_summary", "")
        if lead:
            print(_color(_wrap(lead, indent=6), "dim"))
        print()

    _hr()
    print(_color("  Commands:", "bold"))
    print("    1 3 5 6 8   Pick up to 5 stories for today (unpicked = 'n', flagged = 'x')")
    print("    x 4 9       Toggle bad fit / noise (-1.0 RL) on story numbers")
    print("    v 6         View story #6 details (URL, score breakdown, text preview)")
    print("    q           Quit without saving")
    _hr()


def display_detail(idx: int, art: dict) -> None:
    _clear()
    _hr("═")
    print(_color(f"  Story #{idx} Details — [{art.get('score', 0)}/100]", "bold"))
    _hr("═")
    print()
    print(_color(f"  {art['title']}", "bold"))
    print(_color(f"  Source: ", "dim") + f"{art.get('source_name', 'Unknown')}")
    print(_color(f"  Pillar: ", "dim") + f"{art.get('pillar_label', '')}  |  Scale: {art.get('scale_mode', '')}")
    print(_color(f"  URL:    ", "dim") + f"{art.get('url', '')}")

    alts = art.get("alternate_sources") or []
    if alts:
        print(_color(f"  Clustered alternates ({len(alts)}):", "dim"))
        for a in alts:
            print(f"    - {a.get('source_name', '')}: {a.get('title', '')[:65]}")

    bd = art.get("score_breakdown") or {}
    if bd:
        print()
        _hr()
        print(_color("  Score breakdown (0 Gemini calls):", "cyan"))
        print(
            f"    Core Merit (Pillar {bd.get('pillar_fit', 0):.2f} × Scale {bd.get('scale_fit', 0):.2f}): "
            f"{bd.get('core_merit', 0):.1f}/72"
        )
        print(
            f"    Concreteness: {bd.get('concreteness', 0):.1f}/10   "
            f"Visibility: {bd.get('visibility', 0):.1f}/6   "
            f"RL: {bd.get('rl_adjustment', 0):+.1f} "
            f"(LinUCB {bd.get('linucb_adjustment', 0):+.1f} / Proto {bd.get('proto_adjustment', 0):+.1f})"
        )

    body = re.sub(r"\s+", " ", (art.get("content") or art.get("summary") or "")).strip()
    if body:
        print()
        _hr()
        print(_color("  Extracted text preview:", "cyan"))
        print(_wrap(body[:700] + ("..." if len(body) > 700 else ""), indent=4))

    print()
    _hr()
    input(_color("  Press Enter to return to the slate...", "dim"))


def _parse_indices(raw: str, max_n: int) -> list[int] | None:
    tokens = [t for t in re.split(r"[\s,]+", raw.strip()) if t]
    if not tokens:
        return None
    nums = []
    for t in tokens:
        if not t.isdigit():
            return None
        val = int(t)
        if val < 1 or val > max_n:
            return None
        if val not in nums:
            nums.append(val)
    return nums


def run_gate1() -> None:
    if not CANDIDATES_FILE.exists():
        print("❌  candidates.json not found. Run `uv run python ingest.py` first.")
        sys.exit(1)

    data = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    candidates = data.get("candidates", [])[:TOP_N_TO_REVIEW]
    generated_at = data.get("generated_at", "unknown")

    if not candidates:
        print("❌  No candidates found in candidates.json.")
        sys.exit(1)

    store = load_feedback_store()
    bad_fits: dict[int, str] = {}
    picked_indices: list[int] = []

    while True:
        display_slate(
            candidates,
            generated_at,
            store["bandit"].get("n_decisions", 0),
            bad_fits,
        )
        raw = input("  → ").strip()
        if not raw:
            continue

        low = raw.lower()
        if low == "q":
            print(_color("\n  Exited without saving.", "yellow"))
            return

        if low.startswith("v "):
            nums = _parse_indices(low[2:], len(candidates))
            if nums and len(nums) == 1:
                display_detail(nums[0], candidates[nums[0] - 1])
            else:
                print(_color("  Usage: v <story_number>", "yellow"))
                input(_color("  Press Enter...", "dim"))
            continue

        if low.startswith("x "):
            rest = raw[2:].strip()
            note_part = ""
            if ":" in rest:
                idx_part, note_part = rest.split(":", 1)
            elif " - " in rest:
                idx_part, note_part = rest.split(" - ", 1)
            else:
                idx_part = rest
            nums = _parse_indices(idx_part, len(candidates))
            if nums:
                for n in nums:
                    if n in bad_fits and not note_part.strip():
                        bad_fits.pop(n, None)
                    else:
                        bad_fits[n] = note_part.strip()
            else:
                print(_color("  Usage: x <num1> [num2 ...] [: optional reason]", "yellow"))
                input(_color("  Press Enter...", "dim"))
            continue

        nums = _parse_indices(raw, len(candidates))
        if nums is None:
            print(_color("  Invalid input. Enter story numbers (e.g. `1 3 5 6 8`), `v N`, `x N`, or `q`.", "yellow"))
            input(_color("  Press Enter...", "dim"))
            continue

        if len(nums) > 5:
            print(_color("  Please pick at most 5 stories.", "yellow"))
            input(_color("  Press Enter...", "dim"))
            continue

        overlap = [n for n in nums if n in bad_fits]
        if overlap:
            for n in overlap:
                bad_fits.pop(n, None)

        picked_indices = nums
        break

    note = input(_color("  Optional session note (Enter to skip): ", "dim")).strip()

    approved_this_session = []
    for idx in picked_indices:
        art = dict(candidates[idx - 1])
        art["gate1_index"] = idx
        approved_this_session.append(art)

    for idx, art in enumerate(candidates, 1):
        if idx in picked_indices:
            decision = "y"
            item_note = note
        elif idx in bad_fits:
            decision = "x"
            item_note = bad_fits[idx]
        else:
            decision = "n"
            item_note = ""
        append_feedback(store, art, decision, item_note)

    store["approved_sessions"].append({
        "session_at": datetime.now(timezone.utc).isoformat(),
        "reviewed": len(candidates),
        "approved": [a["title"] for a in approved_this_session],
    })
    save_feedback_store(store)

    Path("shortlist.json").write_text(
        json.dumps(approved_this_session, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Reviewed candidate URLs are retired into seen_urls.json after publish.py succeeds.

    _clear()
    _hr("═")
    print(_color("  🌊 Gate 1 Complete!", "bold"))
    _hr("═")
    print(f"  Approved (y) : {len(approved_this_session)} stories → saved to shortlist.json")
    print(f"  Bad fit  (x) : {len(bad_fits)} stories")
    print(f"  Skipped  (n) : {len(candidates) - len(approved_this_session) - len(bad_fits)} stories")
    print(f"  RL total     : {store['bandit'].get('n_decisions', 0)} decisions in feedback.json")
    _hr("═")


if __name__ == "__main__":
    run_gate1()
