"""
scorer.py — The Puddle Times
Stage 1: 100% offline (0 Gemini calls) gated editorial scorer + LinUCB Contextual Bandit.

Architecture:
  1. Chunked full-text embeddings (all-MiniLM-L6-v2) so stories with anecdotal
     ledes or buried systemic stakes still get full credit.
  2. Gated Core Merit (0-72 pts): Pillar Fit × Ripple & Stakes Scale.
  3. Bounded Modifiers:
     - Factual Concreteness (0-10 pts): numbers, named actors, evidence cues.
     - Story-Level Visibility Correction (0-6 pts): Frontline/Indigenous/Global South
       stakes regardless of outlet.
     - LinUCB Contextual Bandit (-8 to +12 pts): trained on Gate 1 y/n/x feedback
       with a 0-14 decision cold-start ramp to 100% at 50 decisions.
  4. Two-Pass Top-10 Slate Builder: soft pillar floor + max 2 stories per outlet.
"""

import json
import logging
import re
from pathlib import Path

import numpy as np

from text_embedder import encode_texts

logger = logging.getLogger(__name__)

FEEDBACK_FILE = Path("feedback.json")

PILLAR_LABELS = {
    "p1_frontline": "Frontline & Global South",
    "p2_earth_science": "Earth Science & Tipping Points",
    "p3_accountability": "Power, Extraction & Accountability",
    "p4_systemic_shifts": "Systemic & Collective Shifts",
}

# ─────────────────────────────────────────────
#  Conceptual Anchor Bank
# ─────────────────────────────────────────────
PILLAR_ANCHORS: dict[str, list[str]] = {
    "p1_frontline": [
        "Indigenous communities, Native Americans, First Nations, or Aboriginal Australians defending ancestral land, water, and sovereignty from extraction or climate harm.",
        "Climate migration, forced displacement, sea-level relocation, or loss of livelihood and cultural continuity in Global South or frontline communities.",
        "Heatwaves, toxic air pollution, contaminated water, or ecological collapse harming the health, lifespan, and working conditions of marginalized and working-class people.",
    ],
    "p2_earth_science": [
        "Earth system tipping points including rainforest dieback, Arctic permafrost thaw, sea ice loss, major ocean-atmosphere climate oscillations, or Atlantic circulation slowdown.",
        "Peer-reviewed climate science, ocean warming, glacier melt, biodiversity collapse, freshwater depletion, or global carbon and methane budget findings.",
    ],
    "p3_accountability": [
        "Landmark climate lawsuits, supreme court rulings, or constitutional cases holding governments, fossil fuel companies, or polluters legally accountable.",
        "Fossil fuel lobbying, mining expansion, illegal deforestation, corporate greenwashing, climate finance disputes, or state and imperial resource extraction.",
    ],
    "p4_systemic_shifts": [
        "Collective climate action including public protests, worker climate strikes, Indigenous-led blockades, grassroots organizing, and divestment movements.",
        "Structural policy shifts, binding international climate treaties, public transit expansion, agroecology, or community-owned renewable energy cooperatives.",
        "Verified, peer-reviewed, or scalable scientific and engineering breakthroughs for decarbonization, grid-scale storage, low-carbon materials, or pollution remediation.",
    ],
}

SCALE_ANCHORS: dict[str, list[str]] = {
    "planetary_ripple": [
        "Planetary climate drivers, tipping points, global oceans, polar ice sheets, major carbon sinks, or international treaties affecting the Earth system.",
        "Cross-border ecological collapse, global food or water supply shocks, or atmospheric shifts with worldwide downstream consequences.",
    ],
    "structural_precedent": [
        "A landmark court verdict, constitutional ruling, binding regulation, or labor strike that sets a national or international legal and political precedent.",
        "Indigenous land rights victory or systemic policy reform that creates a repeatable template beyond a single locality.",
    ],
    "acute_mass_toll": [
        "Severe regional environmental crisis, hazardous urban air pollution, deadly extreme heatwave, or catastrophic flooding impacting millions of residents.",
        "Major industrial toxic spill, acute river contamination, or mass displacement causing widespread immediate human or ecological harm.",
    ],
}

NOISE_ANCHORS: list[str] = [
    "Unproven startup hype, vague corporate net-zero pledges for 2045, ESG branding, or non-binding sustainability press releases without concrete deployment.",
    "Small isolated municipal park maintenance, neighborhood tree-planting drives, or individual consumer lifestyle recycling tips.",
    "Media outlet self-promotion, journalism award announcements, podcast episode promos, or anniversary recaps.",
    "Evergreen educational explainer, textbook 101 backgrounder, or general 'how does X work' guide not tied to a breaking news event.",
    "Prescriptive opinion column, editorial commentary, or 'here is how to' advice essay rather than news reporting.",
    "Long-form magazine feature, conference talk preview, novelty lifestyle tie-in, or retrospective recap rather than a breaking daily event or major study.",
    "Unrelated general entertainment, celebrity gossip, sports scores, crossword puzzles, or general politics with no ecological or climate link.",
]

EVENT_NEWS_ANCHORS: list[str] = [
    "Breaking daily news event: a court ruled, lawmakers passed or rejected a bill, workers struck, protesters blockaded, a government approved or banned a project, or extreme weather displaced residents.",
    "Major new peer-reviewed scientific study published in Nature, Science, PNAS, or a flagship UN or IPCC report released with new global climate data.",
]

ECO_GROUNDING_ANCHORS: list[str] = [
    "Climate change, global warming, greenhouse gas emissions, fossil fuels, coal, oil, gas, renewable energy, or climate policy and treaties.",
    "Ecosystems, biodiversity, forests, oceans, glaciers, rivers, drought, extreme weather, air or water pollution, mining extraction, or climate displacement.",
]

_EXPLAINER_PREFIX_RE = re.compile(
    r"^(?:explainer|backgrounder|in[- ]depth|fact[- ]?check|q\s*&\s*a)\s*:",
    re.IGNORECASE,
)
_OPED_RE = re.compile(
    r"^(?:opinion|editorial|comment|analysis|spotlight)\s*:|\bhere['’]?s\s+how\s+to\b|\bwhy\s+we\s+must\b|\bwhat\s+we\s+need\b",
    re.IGNORECASE,
)

BANDIT_DIM = 11
RIDGE_LAMBDA = 2.0
UCB_ALPHA = 0.25
COLD_START_MIN = 15
COLD_START_FULL = 50
PROTO_MAX_PER_SIDE = 50
PROTO_TOP_K = 3


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _cal(sim: float, low: float = 0.14, high: float = 0.56) -> float:
    """Calibrate raw cosine similarity from all-MiniLM-L6-v2 onto [0, 1]."""
    return _clamp((sim - low) / (high - low), 0.0, 1.0)


def _chunk_article(title: str, text: str, max_chunks: int = 4) -> list[str]:
    """
    Build overlapping ~200-word chunks across the full article body so stories
    with anecdotal ledes or buried systemic stakes get full credit.
    """
    words = text.split()
    if not words:
        return [title]

    chunks = [f"{title}. {' '.join(words[:180])}"]
    if len(words) > 180:
        step = 160
        win = 210
        start = 140
        while start < len(words) and len(chunks) < max_chunks:
            segment = " ".join(words[start : start + win])
            chunks.append(f"{title}. {segment}")
            start += step
    return chunks


def _score_concreteness(text: str) -> float:
    """
    Deterministic 0-10 factual concreteness score across the full article:
      - Quantitative specificity (numbers, %, $, tons, degrees, dates)
      - Named actors/institutions (multi-word capitalized entities)
      - Evidence cues (study, court, report, dataset, ministry, UN, tribunal)
    """
    sample = text[:5000]
    nums = len(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", sample))
    entities = len(re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){1,3}\b", sample))
    evidence_hits = len(re.findall(
        r"\b(?:study|journal|researchers|scientists|court|ruling|tribunal|"
        r"report|data|satellite|ministry|united nations|ipcc|measured|displaced)\b",
        sample,
        flags=re.IGNORECASE,
    ))

    num_pts = min(nums, 8) / 8.0 * 4.0
    ent_pts = min(entities, 8) / 8.0 * 3.0
    ev_pts = min(evidence_hits, 6) / 6.0 * 3.0
    return round(_clamp(num_pts + ent_pts + ev_pts, 0.0, 10.0), 2)


def _build_lead_summary(article: dict) -> str:
    """Create a crisp 1-line summary for Gate 1 terminal display."""
    raw = (article.get("summary") or article.get("content") or "").strip()
    raw = re.sub(r"\s+", " ", raw)
    if not raw:
        return ""
    first_sent = re.split(r"(?<=[.!?])\s+", raw, maxsplit=1)[0]
    if len(first_sent) > 145:
        return first_sent[:142].rstrip() + "..."
    return first_sent


# ─────────────────────────────────────────────
#  Precompute Anchor Embeddings Once
# ─────────────────────────────────────────────
_ANCHOR_CACHE: dict[str, np.ndarray] | None = None


def _get_anchor_embeddings() -> dict[str, np.ndarray]:
    global _ANCHOR_CACHE
    if _ANCHOR_CACHE is not None:
        return _ANCHOR_CACHE

    cache: dict[str, np.ndarray] = {}
    for k, sents in PILLAR_ANCHORS.items():
        cache[k] = encode_texts(sents)
    for k, sents in SCALE_ANCHORS.items():
        cache[k] = encode_texts(sents)
    cache["noise"] = encode_texts(NOISE_ANCHORS)
    cache["eco"] = encode_texts(ECO_GROUNDING_ANCHORS)
    cache["event_news"] = encode_texts(EVENT_NEWS_ANCHORS)
    _ANCHOR_CACHE = cache
    return cache


# ─────────────────────────────────────────────
#  LinUCB Contextual Bandit
# ─────────────────────────────────────────────

def _init_bandit() -> dict:
    return {
        "A": (np.eye(BANDIT_DIM) * RIDGE_LAMBDA).tolist(),
        "b": np.zeros(BANDIT_DIM).tolist(),
        "n_decisions": 0,
    }


def load_bandit_state(path: Path = FEEDBACK_FILE) -> dict:
    if not path.exists():
        return _init_bandit()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        bandit = data.get("bandit")
        if (
            isinstance(bandit, dict)
            and len(bandit.get("b", [])) == BANDIT_DIM
            and len(bandit.get("A", [])) == BANDIT_DIM
        ):
            return bandit
    except Exception:
        pass
    return _init_bandit()


def update_bandit_state(
    bandit: dict,
    features: list[float],
    reward: float,
) -> dict:
    """Online ridge update: A += x x^T, b += reward * x."""
    if len(features) != BANDIT_DIM:
        return bandit
    x = np.asarray(features, dtype=np.float64)
    A = np.asarray(bandit["A"], dtype=np.float64)
    b = np.asarray(bandit["b"], dtype=np.float64)
    A += np.outer(x, x)
    b += reward * x
    return {
        "A": A.tolist(),
        "b": b.tolist(),
        "n_decisions": int(bandit.get("n_decisions", 0)) + 1,
    }


def _bandit_adjustment(bandit: dict, features: list[float]) -> tuple[float, float]:
    """
    Return (ramped_linucb_pts, raw_ucb_score) mapped to [-5, +7].
    Cold-start ramp: 0% for <15 decisions, linear ramp to 100% at 50 decisions.
    """
    n_dec = int(bandit.get("n_decisions", 0))
    if n_dec < COLD_START_MIN:
        return 0.0, 0.0

    ramp = _clamp((n_dec - COLD_START_MIN) / (COLD_START_FULL - COLD_START_MIN), 0.0, 1.0)
    x = np.asarray(features, dtype=np.float64)
    A = np.asarray(bandit["A"], dtype=np.float64)
    b = np.asarray(bandit["b"], dtype=np.float64)

    A_inv = np.linalg.inv(A)
    theta = A_inv @ b
    mean_pred = float(theta @ x)
    uncertainty = float(np.sqrt(max(0.0, x @ A_inv @ x)))
    ucb = mean_pred + UCB_ALPHA * uncertainty

    # Map ucb (~[-1, +1]) to [-5, +7] scaled by ramp
    if ucb >= 0:
        pts = min(7.0, ucb * 7.0) * ramp
    else:
        pts = max(-5.0, ucb * 5.0) * ramp
    return round(pts, 2), round(ucb, 4)


# ─────────────────────────────────────────────
#  Semantic y / x Prototype Memory
# ─────────────────────────────────────────────

def load_prototype_memory(path: Path = FEEDBACK_FILE) -> dict:
    """Load rolling y (pos) and x (neg) prototype embeddings from feedback.json."""
    empty = {"pos": [], "neg": []}
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        protos = data.get("prototypes")
        if isinstance(protos, dict):
            return {
                "pos": list(protos.get("pos", []))[-PROTO_MAX_PER_SIDE:],
                "neg": list(protos.get("neg", []))[-PROTO_MAX_PER_SIDE:],
            }
    except Exception:
        pass
    return empty


def append_prototype(prototypes: dict, decision: str, text: str) -> dict:
    """Embed a y (pos) or x (neg) story+note and append to the rolling memory bank."""
    if decision not in ("y", "x") or not text.strip():
        return prototypes
    key = "pos" if decision == "y" else "neg"
    emb = encode_texts([text.strip()[:400]])[0].tolist()
    bucket = list(prototypes.get(key, []))
    bucket.append({"text": text.strip()[:240], "emb": emb})
    prototypes[key] = bucket[-PROTO_MAX_PER_SIDE:]
    return prototypes


def _prototype_adjustment(
    c_embs: np.ndarray,
    pos_mat: np.ndarray | None,
    neg_mat: np.ndarray | None,
    n_decisions: int,
) -> float:
    """
    Compute top-K semantic similarity to y vs. x memories, mapped to [-3, +5]
    and scaled by the same 15-50 decision cold-start ramp.
    """
    if n_decisions < COLD_START_MIN or (pos_mat is None and neg_mat is None):
        return 0.0

    ramp = _clamp((n_decisions - COLD_START_MIN) / (COLD_START_FULL - COLD_START_MIN), 0.0, 1.0)

    def _top_k_sim(mat: np.ndarray | None) -> float:
        if mat is None or len(mat) == 0:
            return 0.0
        # Max similarity per prototype across this article's chunks
        per_proto = np.max(c_embs @ mat.T, axis=0)
        k = min(PROTO_TOP_K, len(per_proto))
        top_vals = np.sort(per_proto)[-k:]
        return float(np.mean(top_vals))

    pos_sim = _top_k_sim(pos_mat)
    neg_sim = _top_k_sim(neg_mat)
    delta = pos_sim - neg_sim
    norm = _clamp(delta / 0.25, -1.0, 1.0)

    if norm >= 0:
        pts = norm * 5.0 * ramp
    else:
        pts = norm * 3.0 * ramp
    return round(pts, 2)


# ─────────────────────────────────────────────
#  Main Scoring & Two-Pass Slate Selection
# ─────────────────────────────────────────────

def score_all(articles: list[dict], api_key: str = "") -> list[dict]:
    """
    Score all deduplicated articles offline (0 Gemini calls).
    Returns articles sorted by final gated score descending.
    """
    if not articles:
        return []

    anchors = _get_anchor_embeddings()
    bandit = load_bandit_state()
    prototypes = load_prototype_memory()
    n_decisions = int(bandit.get("n_decisions", 0))
    pos_mat = (
        np.asarray([p["emb"] for p in prototypes["pos"]], dtype=np.float32)
        if prototypes["pos"]
        else None
    )
    neg_mat = (
        np.asarray([p["emb"] for p in prototypes["neg"]], dtype=np.float32)
        if prototypes["neg"]
        else None
    )

    # Batch-encode all article chunks in one pass for speed
    chunk_lists = [
        _chunk_article(a.get("title", ""), a.get("content") or a.get("summary") or "")
        for a in articles
    ]
    flat_chunks = [c for chs in chunk_lists for c in chs]
    flat_embs = encode_texts(flat_chunks)

    idx = 0
    for article, chs in zip(articles, chunk_lists):
        c_embs = flat_embs[idx : idx + len(chs)]
        idx += len(chs)

        # Max cosine similarity across chunks and anchor sentences
        pillar_sims = {}
        for p_key in PILLAR_ANCHORS:
            raw_max = float(np.max(c_embs @ anchors[p_key].T))
            pillar_sims[p_key] = round(_cal(raw_max), 4)

        scale_sims = {}
        for s_key in SCALE_ANCHORS:
            raw_max = float(np.max(c_embs @ anchors[s_key].T))
            scale_sims[s_key] = round(_cal(raw_max), 4)

        noise_raw = float(np.max(c_embs @ anchors["noise"].T))
        noise_sim = round(_cal(noise_raw, low=0.16, high=0.48), 4)

        eco_raw = float(np.mean(np.max(c_embs @ anchors["eco"].T, axis=1)))
        eco_sim = round(_cal(eco_raw, low=0.14, high=0.45), 4)
        eco_gate = _clamp(eco_sim / 0.45, 0.10, 1.0)

        event_raw = float(np.mean(np.max(c_embs @ anchors["event_news"].T, axis=1)))
        event_sim = _cal(event_raw, low=0.14, high=0.46)
        verb_hits = len(re.findall(
            r"\b(?:ruled|passed|rejected|approved|banned|struck|sued|fined|displaced|"
            r"evacuated|collapsed|blockaded|enacted|published\s+in|study\s+finds|report\s+warns)\b",
            f"{article.get('title', '')}. {(article.get('content') or '')[:2000]}",
            flags=re.IGNORECASE,
        ))
        newsiness = round(_clamp(0.70 * event_sim + 0.30 * min(verb_hits, 4) / 4.0, 0.0, 1.0), 3)
        news_mult = _clamp(0.40 + 0.60 * newsiness, 0.40, 1.0)
        if _EXPLAINER_PREFIX_RE.search(article.get("title", "")):
            news_mult = min(news_mult, 0.45)

        best_pillar = max(pillar_sims, key=pillar_sims.get)
        pillar_fit = pillar_sims[best_pillar]

        best_scale = max(scale_sims, key=scale_sims.get)
        scale_high = scale_sims[best_scale]
        scale_fit = _clamp(scale_high - 0.55 * noise_sim, 0.0, 1.0)

        # 1. Core Merit (0-72): Multiplicative Gate with ecological grounding & newsiness
        core_merit = 72.0 * (pillar_fit * scale_fit * eco_gate * news_mult)

        # 2. Factual Concreteness (0-10) + short/zero-fact teaser guard
        body_text = (article.get("content") or article.get("summary") or "").strip()
        full_text = f"{article.get('title', '')}. {body_text}"
        concreteness = _score_concreteness(full_text)
        word_count = len(body_text.split())
        teaser_mult = 0.55 if (word_count < 25 or concreteness < 1.0) else 1.0
        core_merit = round(core_merit * teaser_mult, 2)

        # 3. Story-Level Visibility Correction (0-6)
        p1 = pillar_sims["p1_frontline"]
        visibility = round(6.0 * _clamp((p1 - 0.30) / 0.55, 0.0, 1.0), 2)

        # 4. LinUCB Contextual Bandit (-8 to +12, cold-start ramped)
        features = [
            pillar_sims["p1_frontline"],
            pillar_sims["p2_earth_science"],
            pillar_sims["p3_accountability"],
            pillar_sims["p4_systemic_shifts"],
            scale_sims["planetary_ripple"],
            scale_sims["structural_precedent"],
            scale_sims["acute_mass_toll"],
            noise_sim,
            round(concreteness / 10.0, 4),
            1.0 if article.get("is_discovery") else 0.0,
            1.0,  # bias term
        ]
        linucb_pts, _ = _bandit_adjustment(bandit, features)
        proto_pts = _prototype_adjustment(c_embs, pos_mat, neg_mat, n_decisions)
        rl_pts = round(_clamp(linucb_pts + proto_pts, -8.0, 12.0), 2)
        title_str = article.get("title", "")
        explainer_penalty = -12.0 if _EXPLAINER_PREFIX_RE.search(title_str) else 0.0
        oped_penalty = -10.0 if _OPED_RE.search(title_str) else 0.0

        total = round(
            _clamp(core_merit + concreteness + visibility + rl_pts + explainer_penalty + oped_penalty, 0.0, 100.0),
            1,
        )

        article["score"] = int(round(total))
        article["pillar"] = best_pillar
        article["pillar_label"] = PILLAR_LABELS[best_pillar]
        article["scale_mode"] = best_scale
        article["lead_summary"] = _build_lead_summary(article)
        article["bandit_features"] = features
        article["score_breakdown"] = {
            "core_merit": core_merit,
            "pillar_fit": round(pillar_fit, 3),
            "scale_fit": round(scale_fit, 3),
            "eco_grounding": round(eco_sim, 3),
            "newsiness": newsiness,
            "noise_penalty": round(noise_sim, 3),
            "teaser_mult": teaser_mult,
            "concreteness": concreteness,
            "visibility": visibility,
            "linucb_adjustment": linucb_pts,
            "proto_adjustment": proto_pts,
            "rl_adjustment": rl_pts,
            "explainer_penalty": explainer_penalty,
            "oped_penalty": oped_penalty,
        }

    articles.sort(key=lambda a: a.get("score", 0), reverse=True)
    logger.info(
        f"Offline ML scoring complete for {len(articles)} unique events "
        f"(RL decisions logged: {bandit.get('n_decisions', 0)})"
    )
    return articles


def select_top_slate(
    articles: list[dict],
    top_n: int = 10,
    min_pillar_floor: int = 38,
    max_per_outlet: int = 2,
) -> list[dict]:
    """
    Two-Pass Slate Builder:
      Pass 1 (Soft Coverage Floor): Take the #1 story from each of the 4 Pillars
        only if score >= min_pillar_floor (never forces weak stories in).
      Pass 2 (Pure Merit Fill): Fill remaining slots up to top_n by highest score,
        enforcing max_per_outlet per source.
    """
    if not articles:
        return []

    selected: list[dict] = []
    selected_urls: set[str] = set()
    outlet_counts: dict[str, int] = {}

    def _can_pick(art: dict, min_core_merit: float = 18.0, min_eco: float = 0.0, outlet_cap: int = max_per_outlet) -> bool:
        url = art.get("url", "")
        src = art.get("source_name", "Unknown")
        bd = art.get("score_breakdown") or {}
        if bd.get("core_merit", 0) < min_core_merit:
            return False
        if bd.get("eco_grounding", 0.0) < min_eco:
            return False
        return url not in selected_urls and outlet_counts.get(src, 0) < outlet_cap

    def _pick(art: dict) -> None:
        selected.append(art)
        selected_urls.add(art.get("url", ""))
        src = art.get("source_name", "Unknown")
        outlet_counts[src] = outlet_counts.get(src, 0) + 1

    # Pass 1: Soft 1-per-pillar coverage floor
    for p_key in PILLAR_ANCHORS:
        if len(selected) >= top_n:
            break
        for art in articles:
            if art.get("pillar") == p_key and art.get("score", 0) >= min_pillar_floor and _can_pick(art):
                _pick(art)
                break

    # Pass 2: Pure merit fill up to top_n
    for art in articles:
        if len(selected) >= top_n:
            break
        if _can_pick(art):
            _pick(art)

    # Pass 3 (Thin-day fallback): Relax core_merit to 12.0 ONLY with strong eco_grounding >= 0.25
    if len(selected) < top_n:
        for art in articles:
            if len(selected) >= top_n:
                break
            if _can_pick(art, min_core_merit=12.0, min_eco=0.25, outlet_cap=max_per_outlet + 1):
                _pick(art)

    selected.sort(key=lambda a: a.get("score", 0), reverse=True)
    return selected
