"""
gate1.py — The Puddle Times
Gate 1: Human Story Selection

Reads candidates.json, presents each story for editorial review,
collects approve/reject decisions and optional feedback notes,
then saves everything to feedback.json for the self-learning scorer.

Usage:
    python gate1.py
"""

import json
import os
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

CANDIDATES_FILE = Path("candidates.json")
FEEDBACK_FILE   = Path("feedback.json")
TOP_N_TO_REVIEW = 10   # How many candidates to show for review


# ─────────────────────────────────────────────
#  Terminal helpers
# ─────────────────────────────────────────────

def _clear():
    os.system("cls" if os.name == "nt" else "clear")


def _hr(char="─", width=70):
    print(char * width)


def _wrap(text: str, indent: int = 4, width: int = 70) -> str:
    return textwrap.fill(text, width=width, initial_indent=" " * indent,
                         subsequent_indent=" " * indent)


def _color(text: str, code: str) -> str:
    """Wrap text in ANSI color codes."""
    codes = {
        "green":  "\033[92m",
        "red":    "\033[91m",
        "yellow": "\033[93m",
        "cyan":   "\033[96m",
        "bold":   "\033[1m",
        "dim":    "\033[2m",
        "reset":  "\033[0m",
    }
    return f"{codes.get(code, '')}{text}{codes['reset']}"


# ─────────────────────────────────────────────
#  Feedback persistence
# ─────────────────────────────────────────────

def load_feedback_store() -> dict:
    if FEEDBACK_FILE.exists():
        try:
            return json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"feedback": [], "approved_sessions": []}


def save_feedback_store(store: dict):
    FEEDBACK_FILE.write_text(
        json.dumps(store, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def append_feedback(store: dict, article: dict, approved: bool, feedback_text: str):
    store["feedback"].append({
        "title":       article["title"],
        "url":         article.get("url", ""),
        "source":      article.get("source_name", ""),
        "score":       article.get("score", 0),
        "approved":    approved,
        "feedback":    feedback_text.strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    })


# ─────────────────────────────────────────────
#  Display helpers
# ─────────────────────────────────────────────

def display_story(index: int, total: int, article: dict):
    _clear()
    _hr("═")
    print(_color(f"  🌊 THE PUDDLE TIMES — Gate 1 Review", "bold"))
    print(_color(f"  Story {index} of {total}", "dim"))
    _hr("═")
    print()

    score = article.get("score", 0)
    score_color = "green" if score >= 75 else "yellow" if score >= 55 else "red"
    print(_color(f"  [{score}/100]", score_color) + "  " +
          _color(article["title"], "bold"))
    print()
    print(_color("  Source:", "dim") + f" {article.get('source_name', 'Unknown')}")
    print(_color("  URL:   ", "dim") + f" {article.get('url', '')[:80]}")
    print()

    # Score breakdown
    breakdown = article.get("score_breakdown") or {}
    if breakdown:
        _hr()
        print(_color("  Score breakdown:", "cyan"))
        labels = {
            "scale_reach":        f"Scale / Reach          /25",
            "scientific_urgency": f"Scientific Urgency     /25",
            "actionability":      f"Actionability          /20",
            "human_impact":       f"Human & Eco Impact     /15",
            "source_authority":   f"Source Authority       /15",
        }
        for key, label in labels.items():
            val = breakdown.get(key, "?")
            bar = "█" * (val or 0) + "░" * (int(label.split("/")[1]) - (val or 0))
            print(f"    {label}  {bar}  {val}")

    # Pitch & rationale
    pitch = article.get("one_line_pitch", "")
    rationale = article.get("rationale", "")
    if pitch:
        print()
        _hr()
        print(_color("  Video pitch:", "cyan"))
        print(_wrap(f'"{pitch}"'))
    if rationale:
        print()
        print(_color("  Editorial rationale:", "cyan"))
        print(_wrap(rationale))

    print()
    _hr()


def prompt_decision() -> tuple[bool | None, str]:
    """
    Ask the editor for approve / reject / skip.
    Returns (approved: bool | None, feedback: str).
    None means skip (don't record).
    """
    print(_color("  Decision:", "bold"))
    print("    [a]  ✅  Approve (add to today's shortlist)")
    print("    [r]  ❌  Reject")
    print("    [s]      Skip (don't record)")
    print("    [q]      Quit and save progress")
    print()

    while True:
        choice = input("  → ").strip().lower()
        if choice in ("a", "r", "s", "q"):
            break
        print(_color("  Please enter a, r, s, or q.", "yellow"))

    if choice == "q":
        return None, "__quit__"
    if choice == "s":
        return None, ""

    approved = choice == "a"

    # Optional feedback note
    print()
    print(_color("  Feedback note ", "cyan") +
          _color("(optional — press Enter to skip):", "dim"))
    print(_color("  This will be learned by the scorer for future runs.", "dim"))
    feedback = input("  → ").strip()

    return approved, feedback


# ─────────────────────────────────────────────
#  Main review session
# ─────────────────────────────────────────────

def run_gate1():
    if not CANDIDATES_FILE.exists():
        print("❌  candidates.json not found. Run `python ingest.py` first.")
        sys.exit(1)

    data = json.loads(CANDIDATES_FILE.read_text(encoding="utf-8"))
    candidates = data.get("candidates", [])[:TOP_N_TO_REVIEW]
    generated_at = data.get("generated_at", "unknown")

    if not candidates:
        print("❌  No candidates found in candidates.json.")
        sys.exit(1)

    store = load_feedback_store()
    approved_this_session = []
    reviewed_count = 0

    _clear()
    _hr("═")
    print(_color("  🌊 THE PUDDLE TIMES — Gate 1: Story Selection", "bold"))
    print(f"  Leaderboard from: {generated_at}")
    print(f"  {len(candidates)} stories to review")
    _hr("═")
    print()
    print("  You will approve or reject each story. Your decisions and any")
    print("  feedback notes will be saved and used to improve future scoring.")
    print()
    input(_color("  Press Enter to begin...", "dim"))

    for i, article in enumerate(candidates, 1):
        display_story(i, len(candidates), article)
        approved, feedback = prompt_decision()

        if feedback == "__quit__":
            print()
            print(_color("  Saving progress and quitting...", "yellow"))
            break

        if approved is None:
            # Skip — don't record
            continue

        append_feedback(store, article, approved, feedback)
        reviewed_count += 1

        if approved:
            approved_this_session.append(article)
            print()
            print(_color("  ✅ Approved!", "green"))
        else:
            print()
            print(_color("  ❌ Rejected.", "red"))

        input(_color("  Press Enter to continue...", "dim"))

    # Save feedback
    session_record = {
        "session_at": datetime.now(timezone.utc).isoformat(),
        "reviewed":   reviewed_count,
        "approved":   [a["title"] for a in approved_this_session],
    }
    store["approved_sessions"].append(session_record)
    save_feedback_store(store)

    # Save shortlist for Stage 2
    shortlist_file = Path("shortlist.json")
    shortlist_file.write_text(
        json.dumps(approved_this_session, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    # Summary
    _clear()
    _hr("═")
    print(_color("  🌊 Gate 1 Complete!", "bold"))
    _hr("═")
    print()
    print(f"  Reviewed : {reviewed_count} stories")
    print(f"  Approved : {len(approved_this_session)} stories")
    print(f"  Feedback saved to: {FEEDBACK_FILE}")
    print()

    if approved_this_session:
        print(_color("  ✅ TODAY'S SHORTLIST:", "green"))
        for i, a in enumerate(approved_this_session, 1):
            print(f"    {i}. [{a['score']}/100] {a['title'][:65]}")
            print(_color(f"       Pitch: {a.get('one_line_pitch', '')}", "dim"))
    else:
        print(_color("  No stories approved this session.", "yellow"))

    print()
    _hr()
    print(_color("  Your feedback will shape future scoring. Stage 2 coming soon!", "dim"))
    print()


if __name__ == "__main__":
    run_gate1()
