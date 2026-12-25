"""
design_system.py — The Puddle Times
Shared E1-C visual identity, locked 9:16 editorial geometry, media fitters,
Escher puddle ripple animator, and screen template renderers.
"""

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter

# ─────────────────────────────────────────────
#  E1-C Colour Palette (Escher Woodcut + Pop)
# ─────────────────────────────────────────────
PALETTE = {
    "bg": (218, 210, 194),           # #DAD2C2 Warm Parchment Paper (contrast for Shorts UI)
    "surface": (255, 254, 251),      # #FFFEFB Bright Paper Matting
    "mat": (204, 195, 178),          # #CCC3B2 Warm Stone Mat / Masthead Wash
    "ink": (30, 26, 21),             # #1E1A15 Woodcut Espresso Ink
    "muted": (78, 71, 62),           # #4E473E Earthy Umber Grey
    "accent": (188, 96, 36),         # #BC6024 Burnt Copper
    "accent_text": (255, 253, 249),  # #FFFDF9 Crisp Off-White
    "highlight": (62, 116, 92),      # #3E745C Puddle Reflection Sage
    "tag_bg": (232, 239, 234),       # #E8EFEA Soft Sage Mist
    "sub_bg": (45, 78, 63, 245),     # #2D4E3F Deep Forest-Sage Caption Card
    "sub_text": (248, 246, 240),     # #F8F6F0 Warm Cream Text
    "header_wash": (204, 195, 178),  # #CCC3B2 Masthead Band
}

# ─────────────────────────────────────────────
#  Locked Canvas & Frame Geometry (1080x1920)
# ─────────────────────────────────────────────
CANVAS_W = 1080
CANVAS_H = 1920
MARGIN_X = 48
CONTENT_W = CANVAS_W - 2 * MARGIN_X  # 984px

FRAME_PAD = 14
FRAME_TOP = 216
INNER_W = CONTENT_W - FRAME_PAD * 2  # 956px
INNER_H = 892                        # Tighter vertical rhythm -> 920px outer box
FRAME_BOT = FRAME_TOP + INNER_H + FRAME_PAD * 2  # 1136px
INNER_X = MARGIN_X + FRAME_PAD       # 62px
INNER_Y = FRAME_TOP + FRAME_PAD      # 230px

FPS = 25


def load_font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    bundled = Path("assets/branding/fonts") / Path(path).name
    for candidate in (bundled, Path(path)):
        if candidate.exists():
            try:
                return ImageFont.truetype(str(candidate), size, index=index)
            except Exception:
                continue
    return ImageFont.load_default()


def get_fonts() -> dict:
    return {
        "mono": load_font("/System/Library/Fonts/Menlo.ttc", 24, index=0),
        "mono_sm": load_font("/System/Library/Fonts/Menlo.ttc", 22, index=0),
        "mono_bold": load_font("/System/Library/Fonts/Menlo.ttc", 26, index=1),
        "brand": load_font("/System/Library/Fonts/Avenir Next.ttc", 25, index=6),
        "masthead": load_font("/System/Library/Fonts/Supplemental/Charter.ttc", 68, index=1),
        "closing_title": load_font("/System/Library/Fonts/Supplemental/Charter.ttc", 56, index=1),
        "headline": load_font("/System/Library/Fonts/Supplemental/Charter.ttc", 44, index=1),
        "italic_sub": load_font("/System/Library/Fonts/Supplemental/Charter.ttc", 32, index=2),
        "credit": load_font("/System/Library/Fonts/Supplemental/Charter.ttc", 24, index=2),
        "sub": load_font("/System/Library/Fonts/Avenir Next.ttc", 40, index=2),
        "hero_num": load_font("/System/Library/Fonts/Avenir Next.ttc", 118, index=6),
        "card_num": load_font("/System/Library/Fonts/Avenir Next.ttc", 78, index=6),
        "card_desc": load_font("/System/Library/Fonts/Avenir Next.ttc", 30, index=2),
    }


def draw_wrapped_text(text: str, font: ImageFont.FreeTypeFont, max_width: int) -> list[str]:
    words = text.split()
    lines, cur = [], []
    for w in words:
        test = " ".join(cur + [w])
        bbox = font.getbbox(test)
        if bbox[2] - bbox[0] <= max_width or not cur:
            cur.append(w)
        else:
            lines.append(" ".join(cur))
            cur = [w]
    if cur:
        lines.append(" ".join(cur))
    return lines


def crop_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    w, h = img.size
    scale = max(target_w / w, target_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def fit_contain(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    w, h = img.size
    scale = min(max_w / w, max_h / h)
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def is_white_background_chart(img: Image.Image) -> bool:
    """Heuristic: check border pixels to detect white-background charts/infographics."""
    small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    px = small.load()
    border_vals = []
    for i in range(64):
        for x, y in [(i, 0), (i, 63), (0, i), (63, i)]:
            r, g, b = px[x, y]
            border_vals.append((r + g + b) / 3.0)
    light_ratio = sum(1 for v in border_vals if v > 225) / len(border_vals)
    return light_ratio > 0.65


def fit_media_to_locked_frame(img: Image.Image) -> Image.Image:
    """
    Fit any landscape, portrait, or chart image cleanly into INNER_W x INNER_H:
    - White-background charts -> Warm Matted Fit (Option B)
    - Portrait photos/videos (h > w) -> Blurred Backdrop Fit (Option A)
    - Landscape / square photos/videos -> Cover Fit
    """
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size

    if is_white_background_chart(img):
        mat = Image.new("RGB", (INNER_W, INNER_H), PALETTE["mat"])
        fg = fit_contain(img, INNER_W - 36, INNER_H - 36)
        px = (INNER_W - fg.width) // 2
        py = (INNER_H - fg.height) // 2
        mat.paste(fg, (px, py))
        ImageDraw.Draw(mat).rectangle([px, py, px + fg.width, py + fg.height], outline=PALETTE["ink"], width=2)
        return mat

    if h > w * 1.05:
        bg_blur = crop_cover(img, INNER_W, INNER_H).filter(ImageFilter.GaussianBlur(24))
        dark_overlay = Image.new("RGBA", (INNER_W, INNER_H), (20, 18, 15, 115))
        bg_blur = Image.alpha_composite(bg_blur.convert("RGBA"), dark_overlay).convert("RGB")
        fg = fit_contain(img, INNER_W, INNER_H)
        bg_blur.paste(fg, ((INNER_W - fg.width) // 2, (INNER_H - fg.height) // 2))
        return bg_blur

    return crop_cover(img, INNER_W, INNER_H)


def draw_locked_shell(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    fonts: dict,
    header_left: str,
    badge_left: str,
    badge_right: str,
    progress_frac: float = 0.0,
):
    """Render the consistent E1-C masthead, badges, and locked 984x920 frame box."""
    draw.rectangle([0, 0, CANVAS_W, 124], fill=PALETTE["header_wash"])
    draw.text((MARGIN_X, 78), header_left, font=fonts["brand"], fill=PALETTE["ink"])

    ai_label = "[AI SYNTHESIZED]"
    ai_w = fonts["mono"].getbbox(ai_label)[2] - fonts["mono"].getbbox(ai_label)[0]
    draw.text((CANVAS_W - MARGIN_X - ai_w, 82), ai_label, font=fonts["mono"], fill=PALETTE["muted"])

    draw.line([(MARGIN_X, 122), (CANVAS_W - MARGIN_X, 122)], fill=PALETTE["ink"], width=4)
    draw.line([(MARGIN_X, 130), (CANVAS_W - MARGIN_X, 130)], fill=PALETTE["highlight"], width=4)

    cw = fonts["mono_bold"].getbbox(badge_left)[2] - fonts["mono_bold"].getbbox(badge_left)[0]
    draw.rounded_rectangle([MARGIN_X, 148, MARGIN_X + cw + 40, 196], radius=6, fill=PALETTE["accent"])
    draw.text((MARGIN_X + 20, 155), badge_left, font=fonts["mono_bold"], fill=PALETTE["accent_text"])

    src_x = MARGIN_X + cw + 56
    sw = fonts["mono_bold"].getbbox(badge_right)[2] - fonts["mono_bold"].getbbox(badge_right)[0]
    draw.rounded_rectangle(
        [src_x, 148, src_x + sw + 32, 196],
        radius=6,
        fill=PALETTE["tag_bg"],
        outline=PALETTE["highlight"],
        width=2,
    )
    draw.text((src_x + 16, 155), badge_right, font=fonts["mono_bold"], fill=PALETTE["ink"])

    # Outer locked frame + copper offset shadow
    draw.rectangle(
        [MARGIN_X + 11, FRAME_TOP + 11, CANVAS_W - MARGIN_X + 11, FRAME_BOT + 11],
        fill=PALETTE["accent"],
    )
    draw.rectangle(
        [MARGIN_X, FRAME_TOP, CANVAS_W - MARGIN_X, FRAME_BOT],
        fill=PALETTE["surface"],
        outline=PALETTE["ink"],
        width=3,
    )

    if progress_frac > 0.0:
        bar_y = FRAME_BOT + 22
        draw.rectangle([MARGIN_X, bar_y, CANVAS_W - MARGIN_X, bar_y + 5], fill=PALETTE["mat"])
        fill_w = int(CONTENT_W * max(0.0, min(1.0, progress_frac)))
        draw.rectangle([MARGIN_X, bar_y, MARGIN_X + fill_w, bar_y + 5], fill=PALETTE["highlight"])


def draw_subtitle_card(draw: ImageDraw.ImageDraw, fonts: dict, text: str, y1: int):
    if not text.strip():
        return
    sub_x1 = MARGIN_X
    sub_x2 = CANVAS_W - 150  # Leave right edge clear for TikTok/Reels/Shorts buttons
    sub_lines = draw_wrapped_text(text, fonts["sub"], sub_x2 - sub_x1 - 56)
    line_h = 54
    sub_h = len(sub_lines) * line_h + 40
    y2 = y1 + sub_h

    draw.rounded_rectangle([sub_x1, y1, sub_x2, y2], radius=12, fill=PALETTE["sub_bg"])
    draw.rectangle([sub_x1, y1 + 14, sub_x1 + 9, y2 - 14], fill=PALETTE["accent"])
    cy = y1 + 20
    for line in sub_lines:
        draw.text((sub_x1 + 30, cy), line, font=fonts["sub"], fill=PALETTE["sub_text"])
        cy += line_h


# ─────────────────────────────────────────────
#  Escher Puddle Ripple Generator (0 Tokens)
# ─────────────────────────────────────────────
def render_puddle_matted_frame(art_resized: Image.Image) -> Image.Image:
    """Center a puddle artwork cleanly inside the 956x892 Warm Stone Mat."""
    mat = Image.new("RGB", (INNER_W, INNER_H), PALETTE["mat"])
    nw, nh = art_resized.size
    px = (INNER_W - nw) // 2
    py = (INNER_H - nh) // 2
    mat.paste(art_resized, (px, py))
    ImageDraw.Draw(mat).rectangle([px, py, px + nw, py + nh], outline=PALETTE["ink"], width=2)
    return mat


def fit_puddle_art(puddle_art: Image.Image) -> Image.Image:
    """Resize puddle artwork to fill the Warm Stone Mat evenly with a neat border."""
    ew, eh = puddle_art.size
    scale = min((INNER_W - 36) / ew, (INNER_H - 36) / eh)
    return puddle_art.resize((int(ew * scale), int(eh * scale)), Image.Resampling.LANCZOS)


def apply_puddle_ripples(
    art: Image.Image,
    phase: float,
    num_rings: int = 2,
    strength: float = 9.0,
    center_frac: tuple[float, float] = (0.51, 0.48),
) -> Image.Image:
    """
    Animate expanding concentric water ripples localized to the central puddle
    reflection (both bright water and reflected banyan silhouettes) while keeping
    the surrounding mud tracks rock-steady. `phase` goes 0.0 -> 1.0 per cycle.
    """
    w, h = art.size
    src = art.load()
    out = art.copy()
    dst = out.load()
    cx, cy = w * center_frac[0], h * center_frac[1]
    rx, ry = w * 0.34, h * 0.195
    max_r = min(w, h) * 0.40

    # Precompute active expanding ring radii
    ring_radii = [((phase + k / num_rings) % 1.0) * max_r for k in range(num_rings)]
    ring_w = max_r * 0.16

    x_min = max(1, int(cx - rx * 1.05))
    x_max = min(w - 1, int(cx + rx * 1.05))
    y_min = max(1, int(cy - ry * 1.05))
    y_max = min(h - 1, int(cy + ry * 1.05))

    for y in range(y_min, y_max):
        dy = y - cy
        for x in range(x_min, x_max):
            dx = x - cx
            norm_r = math.hypot(dx / rx, dy / ry)
            if norm_r > 1.0:
                continue
            dist = math.hypot(dx * 0.88, dy * 1.18)
            if dist < 4.0:
                continue

            r0, g0, b0 = src[x, y]
            luma = (r0 + g0 + b0) / 3.0
            # Inside inner 72% puddle bowl, ripple both bright water and reflected trees;
            # near rim (0.72..1.0), restrict to bright water so mud ridges stay locked.
            if norm_r <= 0.72:
                water_mask = 1.0 if luma > 75.0 else max(0.0, (luma - 50.0) / 25.0)
            else:
                if luma < 140.0:
                    continue
                water_mask = min(1.0, (luma - 140.0) / 45.0)
            if water_mask <= 0.0:
                continue

            radial_fade = max(0.0, 1.0 - norm_r ** 2)

            disp = 0.0
            crest_sum = 0.0
            for r_cur in ring_radii:
                delta = abs(dist - r_cur)
                if delta < ring_w:
                    env = 0.5 * (1.0 + math.cos(math.pi * delta / ring_w))
                    w_sin = math.sin((dist - r_cur) * 0.22)
                    disp += w_sin * strength * env
                    crest_sum += env * max(0.0, w_sin)

            if abs(disp) < 0.15:
                continue

            disp *= water_mask * radial_fade
            sx = int(max(0, min(w - 1, x - (dx / dist) * disp)))
            sy = int(max(0, min(h - 1, y - (dy / dist) * disp)))
            rs, gs, bs = src[sx, sy]
            crest = int(13 * crest_sum * water_mask * radial_fade)
            dst[x, y] = (min(255, rs + crest), min(255, gs + crest), min(255, bs + crest))

    return out


# ─────────────────────────────────────────────
#  Full Screen Template Compositors
# ─────────────────────────────────────────────
def compose_start_banner_frame(
    puddle_art: Image.Image,
    date_label: str,
    phase: float = 0.0,
    show_subtitle: bool = True,
    total_stories: int = 5,
) -> Image.Image:
    """Render one frame of Start Banner 2A with animated puddle ripples."""
    fonts = get_fonts()
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), PALETTE["bg"])
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw_locked_shell(
        canvas, draw, fonts,
        header_left=date_label.upper(),
        badge_left="DAILY EDITION",
        badge_right=f"{total_stories} STORIES · 120 SEC",
    )

    art_resized = fit_puddle_art(puddle_art)
    rippled = apply_puddle_ripples(art_resized, phase=phase, num_rings=2, strength=9.5)
    mat = render_puddle_matted_frame(rippled)
    canvas.paste(mat, (INNER_X, INNER_Y))

    my = FRAME_BOT + 42
    draw.text((MARGIN_X, my), "The Puddle Times", font=fonts["masthead"], fill=PALETTE["ink"])
    my += 80
    draw.text((MARGIN_X, my), "Daily Climate News", font=fonts["italic_sub"], fill=PALETTE["muted"])
    my += 56
    draw.line([(MARGIN_X, my), (MARGIN_X + 140, my)], fill=PALETTE["accent"], width=7)
    draw.line([(MARGIN_X + 150, my), (MARGIN_X + 240, my)], fill=PALETTE["highlight"], width=7)

    if show_subtitle:
        draw_subtitle_card(draw, fonts, "Here is today's edition of The Puddle Times.", my + 30)
    return canvas


def compose_story_frame(
    fitted_media: Image.Image,
    story_idx: int,
    total_stories: int,
    source_name: str,
    headline: str,
    subtitle: str,
    progress_frac: float = 0.0,
) -> Image.Image:
    """Render one frame of a news story byte inside the locked E1-C layout."""
    fonts = get_fonts()
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), PALETTE["bg"])
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw_locked_shell(
        canvas, draw, fonts,
        header_left="THE PUDDLE TIMES",
        badge_left=f"{story_idx:02d} / {total_stories:02d}",
        badge_right=source_name.upper(),
        progress_frac=progress_frac,
    )

    canvas.paste(fitted_media, (INNER_X, INNER_Y))

    hy = FRAME_BOT + 42
    for line in draw_wrapped_text(headline, fonts["headline"], CONTENT_W)[:2]:
        draw.text((MARGIN_X, hy), line, font=fonts["headline"], fill=PALETTE["ink"])
        hy += 54
    draw.line([(MARGIN_X, hy + 14), (MARGIN_X + 110, hy + 14)], fill=PALETTE["accent"], width=7)
    draw.line([(MARGIN_X + 118, hy + 14), (MARGIN_X + 190, hy + 14)], fill=PALETTE["highlight"], width=7)

    draw_subtitle_card(draw, fonts, subtitle, hy + 42)
    return canvas


def compose_closing_vitals_frame(
    key_stat_num: str,
    key_stat_desc: str,
    key_stat_source: str,
    co2_ppm: str = "431.3",
    sea_ice_mkm2: str = "10.53",
    sea_level_mm: str = "+85.0",
    ocean_temp_c: str = "+1.12",
    subtitle: str = "",
) -> Image.Image:
    """Render the 4B Hybrid Closing Climate Vitals screen in the locked E1-C frame."""
    fonts = get_fonts()
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), PALETTE["bg"])
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw_locked_shell(
        canvas, draw, fonts,
        header_left="THE PUDDLE TIMES · CLOSING",
        badge_left="CLIMATE VITALS",
        badge_right="DAILY TELEMETRY",
        progress_frac=1.0,
    )

    # 4B Hybrid Dashboard inside INNER_W x INNER_H (956 x 892)
    draw.rectangle([INNER_X, INNER_Y, INNER_X + INNER_W, INNER_Y + INNER_H], fill=PALETTE["bg"])
    pad = 22
    top_card_h = 415
    tx1, ty1 = INNER_X + pad, INNER_Y + pad
    tx2, ty2 = INNER_X + INNER_W - pad, INNER_Y + pad + top_card_h

    draw.rectangle([tx1, ty1, tx2, ty2], fill=PALETTE["surface"], outline=PALETTE["ink"], width=3)
    draw.rectangle([tx1, ty1, tx2, ty1 + 54], fill=PALETTE["highlight"])
    draw.text((tx1 + 24, ty1 + 14), "KEY CLIMATE STAT TODAY", font=fonts["mono_bold"], fill=PALETTE["accent_text"])

    draw.text((tx1 + 28, ty1 + 76), key_stat_num, font=fonts["hero_num"], fill=PALETTE["accent"])
    dy = ty1 + 222
    for line in draw_wrapped_text(key_stat_desc, fonts["card_desc"], (tx2 - tx1) - 56)[:3]:
        draw.text((tx1 + 28, dy), line, font=fonts["card_desc"], fill=PALETTE["ink"])
        dy += 42
    draw.text((tx1 + 28, ty2 - 42), f"SOURCE: {key_stat_source.upper()}", font=fonts["mono_sm"], fill=PALETTE["muted"])

    # Bottom 2x2 live planetary telemetry grid
    gap = 18
    by1 = ty2 + gap
    by2 = INNER_Y + INNER_H - pad
    col_w = (INNER_W - pad * 2 - gap) // 2
    row_h = (by2 - by1 - gap) // 2

    baselines = [
        ("ATMOSPHERIC CO2", co2_ppm, "ppm", "NOAA Mauna Loa", PALETTE["accent"]),
        ("ARCTIC SEA ICE", sea_ice_mkm2, "M km²", "NSIDC Daily v4", PALETTE["highlight"]),
        ("SEA LEVEL RISE", sea_level_mm, "mm vs 1993", "NOAA Sentinel-6", PALETTE["highlight"]),
        ("OCEAN TEMP", ocean_temp_c, "°C anomaly", "NOAA NCEI", PALETTE["accent"]),
    ]
    for idx, (lbl, num, unit, src, col) in enumerate(baselines):
        r_idx, c_idx = divmod(idx, 2)
        cx1 = INNER_X + pad + c_idx * (col_w + gap)
        cy1 = by1 + r_idx * (row_h + gap)
        cx2 = cx1 + col_w
        cy2 = cy1 + row_h
        draw.rectangle([cx1, cy1, cx2, cy2], fill=PALETTE["surface"], outline=PALETTE["ink"], width=3)
        draw.rectangle([cx1, cy1, cx2, cy1 + 8], fill=col)
        draw.text((cx1 + 20, cy1 + 18), lbl, font=fonts["mono_bold"], fill=PALETTE["muted"])
        draw.text((cx1 + 20, cy1 + 56), f"{num}", font=fonts["card_num"], fill=col)
        num_w = int(draw.textlength(f"{num} ", font=fonts["card_num"]))
        draw.text((cx1 + 20 + num_w, cy1 + 88), unit, font=fonts["mono_bold"], fill=PALETTE["ink"])
        draw.text((cx1 + 20, cy2 - 34), src, font=fonts["mono_sm"], fill=PALETTE["muted"])

    # Closing sign-off & subtitle CTA
    my = FRAME_BOT + 42
    draw.text((MARGIN_X, my), "The Puddle Times", font=fonts["closing_title"], fill=PALETTE["ink"])
    my += 68
    draw.text((MARGIN_X, my), "Same sky in every puddle. See you in tomorrow's edition.", font=fonts["italic_sub"], fill=PALETTE["muted"])
    my += 54
    draw.line([(MARGIN_X, my), (MARGIN_X + 130, my)], fill=PALETTE["accent"], width=7)
    draw.line([(MARGIN_X + 140, my), (MARGIN_X + 220, my)], fill=PALETTE["highlight"], width=7)

    if subtitle:
        draw_subtitle_card(draw, fonts, subtitle, my + 28)

    return canvas
