"""UntilHome demo sample (first ~40s): sticker-explainer + kinetic type.
PIL frame renderer piped to ffmpeg. 1920x1080 30fps.
"""
import json, math, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BASE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(BASE, "..", "site")
W, H, FPS = 1920, 1080, 30
SAND = (230, 219, 199); SAND2 = (222, 208, 182)
COBALT = (6, 43, 138); INK = (28, 32, 48); WHITE = (255, 255, 255)
CREAM = (250, 246, 238); MUTED = (96, 92, 82); RED = (179, 38, 30)

BESLEY = os.path.join(BASE, "assets/Besley.ttf")
SANS = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
SANSB = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
SANSSB = "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf"
_fonts = {}
def font(path, size):
    k = (path, size)
    if k not in _fonts:
        f = ImageFont.truetype(path, size)
        if path == BESLEY:
            try: f.set_variation_by_axes([700])
            except Exception: pass
        _fonts[k] = f
    return _fonts[k]

pets = json.load(open(os.path.join(SITE, "pets.json")))
vo = json.load(open(os.path.join(BASE, "assets/vo/meta_v2.json")))
GAP, SPEED = 0.15, 1.06
starts, t = [], 0.4
for m in vo:
    starts.append(t); t += m["dur"] / SPEED + GAP
VO_END = t
CLOSE = 3.0
TOTAL = VO_END + CLOSE
print("vo_end", round(VO_END, 2), "total", round(TOTAL, 2), "starts", [round(s,2) for s in starts])

DISPLAY_SUBS = [
    "Some pets are adopted in days.",
    "Others wait months — older, shy, or simply photographed badly.",
    "In PetFinder.my's data, half of all pets wait a month or more.",
    "And the ones who wait longest are the least likely to be funded.",
    "UntilHome turns a one-off donation into a fostering relationship.",
    "For RM15 a month, you foster one specific pet from afar —",
    "and stay with them, with photo and health updates, until they're home.",
    "Then your sponsorship rolls over to the next pet still waiting.",
    "Month by month, you follow the journey — first photo, health check, milestones — until adoption day.",
    "Our model predicts which pets will wait longest.",
    "Four gradient-boosting models, blended with text and photo models, score every listing.",
    "Of the pets it flags as highest risk, 78.7% really do wait a month or more —",
    "against a 49.7% base rate. Money goes where the wait actually is.",
    "Part of the wait is presentation.",
    "Photo Coach scores a rescuer's photo on their own device. Grumpy's scored 40 out of 100.",
    "One tap on Enhance fixes exposure and framing — the model re-scores it: 54.",
    "Enhancement only. The original photo's hash stays in the ledger.",
    "Every sponsorship creates a shareable journey card — sponsors bring their friends in.",
    "Every ringgit is verifiable.",
    "Each sponsorship record is hash-chained to the one before it.",
    "Verify the whole chain in your browser. Green means intact.",
    "If anyone quietly edits a record, verification fails on the spot.",
    "No cryptocurrency, no tokens. Just proof.",
    "It runs as a static site with on-device AI —",
    "under $1 per 1,000 users, so rescuers keep the money.",
    "You can't adopt them all. But you can stay — until they're home.",
]

def clamp01(x): return max(0.0, min(1.0, x))
def ease(x): x = clamp01(x); return 1 - (1 - x) ** 3
def pop(x):  # overshoot
    x = clamp01(x); c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
def lerp(a, b, x): return a + (b - a) * x

def rounded(im, rad):
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, im.size[0]-1, im.size[1]-1], rad, fill=255)
    out = Image.new("RGBA", im.size, (0, 0, 0, 0)); out.paste(im, (0, 0), mask)
    return out

def make_sticker(pet, w, h):
    """Photo with thick white sticker border + name/risk chip. Returns RGBA."""
    src = Image.open(os.path.join(SITE, pet["photo"])).convert("RGB")
    # center crop to w:h
    tw, th = w - 28, h - 28
    scale = max(tw / src.width, th / src.height)
    src = src.resize((int(src.width * scale) + 1, int(src.height * scale) + 1), Image.LANCZOS)
    x = (src.width - tw) // 2; y = (src.height - th) // 2
    src = src.crop((x, y, x + tw, y + th))
    card = Image.new("RGBA", (w, h), WHITE + (255,))
    card.alpha_composite(rounded(src, 26), (14, 14))
    card = rounded(card, 38)
    d = ImageDraw.Draw(card)
    # name tag bottom-left
    label = pet["name"]
    f = font(SANSB, max(22, w // 16))
    twd = d.textlength(label, font=f)
    d.rounded_rectangle([26, h - 88, 26 + twd + 36, h - 30], 29, fill=COBALT + (255,))
    d.text((44, h - 88 + (58 - f.size) / 2 - 2), label, font=f, fill=WHITE)
    return card

STICK = {}
def sticker(idx, w, h):
    k = (idx, w, h)
    if k not in STICK: STICK[k] = make_sticker(pets[idx], w, h)
    return STICK[k]

_ROT_CACHE = {}
def paste_rot(base, im, cx, cy, angle=0, scale=1.0, alpha=1.0):
    # cache final rotated layer (with shadow baked) by quantized params
    key = (hash(im.resize((16,16)).tobytes()), im.size, angle, round(scale, 2), round(alpha, 2))
    layer = _ROT_CACHE.get(key)
    if layer is None:
        work = im
        if scale != 1.0:
            work = work.resize((max(1, int(work.width * scale)), max(1, int(work.height * scale))), Image.LANCZOS)
        if alpha < 1.0:
            a = work.split()[3].point(lambda v: int(v * alpha)); work = work.copy(); work.putalpha(a)
        sh = Image.new("RGBA", work.size, (0, 0, 0, 0))
        sh.paste((30, 30, 60, int(90 * alpha)), (0, 0), work.split()[3])
        sh = sh.filter(ImageFilter.GaussianBlur(14))
        pad = 60
        layer = Image.new("RGBA", (work.width + pad * 2, work.height + pad * 2), (0, 0, 0, 0))
        layer.alpha_composite(sh, (pad + 10, pad + 16))
        layer.alpha_composite(work, (pad, pad))
        if angle:
            layer = layer.rotate(angle, expand=True, resample=Image.BICUBIC)
        if len(_ROT_CACHE) < 4000:
            _ROT_CACHE[key] = layer
    base.alpha_composite(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)))

_BG = None
def bg_canvas(t):
    global _BG
    if _BG is not None:
        return _BG.copy()
    im = Image.new("RGBA", (W, H), SAND + (255,))
    d = ImageDraw.Draw(im)
    # dotted grid, slow drift (camera pan feel)
    ox = int(-(t * 6) % 64); oy = int(-(t * 3) % 64)
    for gx in range(ox, W, 64):
        for gy in range(oy, H, 64):
            d.ellipse([gx-3, gy-3, gx+3, gy+3], fill=SAND2 + (255,))
    _BG = im
    return im.copy()

def wrap(d, text, f, maxw):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        if d.textlength(cur + " " + wd, font=f) <= maxw: cur = (cur + " " + wd).strip()
        else: lines.append(cur); cur = wd
    if cur: lines.append(cur)
    return lines

def kinetic(d, text, x, y, size, t, t0, color=INK, maxw=820, lh=1.12, align="left"):
    """Words stagger in with rise+fade. Returns bottom y."""
    f = font(BESLEY, size)
    lines = wrap(d, text, f, maxw)
    wi = 0
    for li, line in enumerate(lines):
        lw = d.textlength(line, font=f)
        cx = x if align == "left" else x - lw / 2
        for wd in line.split():
            p = ease((t - t0 - wi * 0.09) / 0.45)
            if p > 0:
                col = color + (int(255 * p),) if len(color) == 3 else color
                d.text((cx, y + li * size * lh + (1 - p) * 36), wd, font=f, fill=col)
            cx += d.textlength(wd + " ", font=f); wi += 1
    return y + len(lines) * size * lh

def chip(d, cx, cy, text, t, t0, bg=COBALT, fg=WHITE, size=34):
    p = pop((t - t0) / 0.5)
    if p <= 0: return
    f = font(SANSB, size); tw = d.textlength(text, font=f)
    w2, h2 = (tw + 56) * p / 2, 34 * p
    d.rounded_rectangle([cx - w2, cy - h2, cx + w2, cy + h2], h2, fill=bg + (255,))
    if p > 0.7: d.text((cx - tw / 2, cy - size * 0.62), text, font=f, fill=fg)

def card(d, x, y, w, h, t, t0, fill=CREAM):
    p = pop((t - t0) / 0.55)
    if p <= 0: return 0
    cx, cy = x + w / 2, y + h / 2
    w2, h2 = w * p / 2, h * p / 2
    d.rounded_rectangle([cx - w2 + 8, cy - h2 + 12, cx + w2 + 8, cy + h2 + 12], 34, fill=(30, 30, 60, 60))
    d.rounded_rectangle([cx - w2, cy - h2, cx + w2, cy + h2], 34, fill=fill + (255,),
                        outline=WHITE + (255,), width=8)
    return p

def subtitle(d, t):
    for i, s in enumerate(starts):
        if s <= t < s + vo[i]["dur"] / SPEED + GAP:
            text = DISPLAY_SUBS[i]
            f = font(SANSSB, 40)
            lines = wrap(d, text, f, 1500)
            th = len(lines) * 52 + 28
            tw = max(d.textlength(l, font=f) for l in lines) + 64
            x0, y0 = (W - tw) / 2, H - th - 36
            d.rounded_rectangle([x0, y0, x0 + tw, y0 + th], 24, fill=(10, 18, 48, 225))
            for li, l in enumerate(lines):
                d.text(((W - d.textlength(l, font=f)) / 2, y0 + 14 + li * 52), l, font=f, fill=WHITE)
            return

def scene(t):
    s = starts
    if t >= s[25]:  # closing cobalt kinetic type
        im = Image.new("RGBA", (W, H), COBALT + (255,))
        d = ImageDraw.Draw(im)
        p = ease((t - VO_END) / 0.5)
        kinetic(d, "You can't adopt them all.", W/2, 280, 88, t, s[25] + 0.1, WHITE, 1600, align="center")
        kinetic(d, "You can stay until they're home.", W/2, 410, 84, t, s[25] + 2.2, (255, 214, 120), 1700, align="center")
        if t > s[25] + 3.6:
            f = font(SANSB, 52); txt = "UntilHome"
            a = int(255 * ease((t - s[25] - 3.6) / 0.5))
            d.text(((W - d.textlength(txt, font=f)) / 2, 640), txt, font=f, fill=WHITE + (a,))
            f2 = font(SANS, 30)
            disc = "Prototype demo · historical PetFinder.my starter data · payments are sandbox simulations"
            d.text(((W - d.textlength(disc, font=f2)) / 2, 960), disc, font=f2, fill=(200, 214, 245, a))
        d = ImageDraw.Draw(im); subtitle(d, t)
        return im

    im = bg_canvas(t); d = ImageDraw.Draw(im)
    # header brand
    f = font(SANSB, 36); d.text((64, 48), "UntilHome", font=f, fill=COBALT)
    d.text((64 + d.textlength("UntilHome ", font=f), 48), "· foster from afar", font=font(SANS, 36), fill=MUTED)

    if t < s[2]:  # hook: Bb Girl + others appear
        big = sticker(0, 640, 760)
        sc = pop((t - 0.15) / 0.7)
        drift = math.sin(t * 0.7) * 8
        paste_rot(im, big, 1380, 540 + drift, angle=-2.5, scale=max(0.01, sc) * (1 + 0.02 * t))
        kinetic(d, "Some pets are adopted in days.", 110, 270, 88, t, s[0] + 0.1, INK, 900)
        if t >= s[1]:
            kinetic(d, "Others wait months.", 110, 510, 84, t, s[1] + 0.1, COBALT, 1000)
            for i, (idx, cx, cy, ang) in enumerate([(1, 300, 825, -5), (2, 640, 840, 4), (3, 980, 825, -3)]):
                p = pop((t - s[1] - 0.5 - i * 0.35) / 0.6)
                if p > 0: paste_rot(im, sticker(idx, 260, 310), cx, cy, angle=ang, scale=max(0.01, p))
        chip(d, 1380, 150, "Bb Girl · wait-risk 93%", t, s[0] + 1.2)
    elif t < s[4]:  # data + least funded
        kinetic(d, "Half of all pets wait a month or more.", 110, 150, 80, t, s[2] + 0.1, INK, 1200)
        if card(d, 110, 430, 1050, 300, t, s[2] + 0.6) > 0.8:
            f = font(BESLEY, 140); d.text((170, 455), "50%", font=f, fill=COBALT)
            d.text((560, 510), "wait 31+ days", font=font(SANSB, 54), fill=INK)
            d.text((560, 585), "PetFinder.my data · 14,993 profiles", font=font(SANS, 34), fill=MUTED)
            bw = 900 * ease((t - s[2] - 1.0) / 1.2)
            d.rounded_rectangle([170, 665, 1070, 697], 16, fill=SAND2 + (255,))
            if bw > 32: d.rounded_rectangle([170, 665, 170 + bw * 0.5, 697], 16, fill=COBALT + (255,))
        paste_rot(im, sticker(0, 520, 620), 1500, 520, angle=2.5,
                  scale=max(0.01, pop((t - s[2] - 0.3) / 0.6)))
        if t >= s[3]:
            kinetic(d, "The longest wait gets funded last.", 110, 810, 68, t, s[3] + 0.1, RED, 1350)
            chip(d, 1580, 875, "least likely to be funded", t, s[3] + 0.8, bg=RED, size=30)
    elif t < s[5]:  # concept
        kinetic(d, "Not a one-off donation.", 110, 185, 88, t, s[4] + 0.1, INK, 1400)
        kinetic(d, "A fostering relationship.", 110, 300, 88, t, s[4] + 1.6, COBALT, 1400)
        for i, (idx, cx, ang) in enumerate([(4, 420, -4), (5, 820, 3), (6, 1220, -3), (7, 1620, 4)]):
            p = pop((t - s[4] - 0.4 - i * 0.3) / 0.6)
            if p > 0: paste_rot(im, sticker(idx, 330, 400), cx, 735, angle=ang, scale=max(0.01, p))
    elif t < s[7]:  # RM15 + updates
        paste_rot(im, sticker(0, 560, 670), 460, 550, angle=-2,
                  scale=max(0.01, pop((t - s[5]) / 0.6)))
        if card(d, 860, 190, 900, 300, t, s[5] + 0.4) > 0.8:
            d.text((930, 215), "RM15", font=font(BESLEY, 150), fill=COBALT)
            d.text((1445, 300), "/ month", font=font(SANSB, 54), fill=INK)
            d.text((935, 405), "foster one specific pet, from afar", font=font(SANS, 38), fill=MUTED)
        updates = [("Photo update", "week 2 · eating well"), ("Health update", "vaccinated, dewormed"),
                   ("Milestone", "first tail wag on camera")]
        for i, (a, b) in enumerate(updates):
            tt = s[6] + i * 1.1
            if card(d, 860, 540 + i * 150, 900, 128, t, tt) > 0.8:
                d.ellipse([915, 585 + i * 150, 955, 625 + i * 150], fill=COBALT + (255,))
                d.text((985, 572 + i * 150), a, font=font(SANSB, 42), fill=INK)
                d.text((985, 622 + i * 150), b, font=font(SANS, 34), fill=MUTED)
    elif t < s[8]:  # rollover
        kinetic(d, "Adopted? Your sponsorship rolls on.", 110, 170, 80, t, s[7] + 0.1, INK, 1700)
        paste_rot(im, sticker(0, 480, 580), 480, 620, angle=-3, scale=max(0.01, pop((t - s[7]) / 0.6)))
        chip(d, 480, 330, "Bb Girl · ADOPTED", t, s[7] + 1.0, bg=(28, 107, 58))
        p = ease((t - s[7] - 1.4) / 0.8)
        if p > 0:
            x0, x1, cy = 780, 780 + 330 * p, 620
            d.line([x0, cy, x1, cy], fill=COBALT + (255,), width=16)
            d.polygon([(x1, cy - 34), (x1 + 56, cy), (x1, cy + 34)], fill=COBALT + (255,))
        paste_rot(im, sticker(1, 480, 580), 1440, 620, angle=3,
                  scale=max(0.01, pop((t - s[7] - 1.8) / 0.6)))
        chip(d, 1440, 330, "next pet still waiting", t, s[7] + 2.4)

    elif t < s[9]:  # fostering journey timeline pan
        kinetic(d, "Your fostering journey.", 110, 120, 80, t, s[8] + 0.1, INK, 1400)
        steps = [("Month 0", "You foster Bb Girl", "RM15 / month", 0),
                 ("Month 1", "Photo update", "eating well, braver", 0),
                 ("Month 2", "Health check", "vaccinated, dewormed", 0),
                 ("Month 3", "Milestone", "first tail wag on camera", 0),
                 ("Month 4", "Adopted!", "home at last", 0),
                 ("Rollover", "Next pet waiting", "no gap month", 1)]
        dur = s[9] - s[8]
        pan = 1050 * ease((t - s[8] - 0.6) / max(1.0, dur - 1.4))
        for i, (a, b, c, idx) in enumerate(steps):
            cx = 400 + i * 470 - pan
            if cx < -320 or cx > 2240: continue
            p = pop((t - s[8] - 0.3 - i * 0.35) / 0.55)
            if p <= 0: continue
            paste_rot(im, sticker(idx, 360, 430), cx, 520, angle=(-2 if i % 2 else 2),
                      scale=max(0.01, p))
            d = ImageDraw.Draw(im)
            chip(d, cx, 255, a, t, s[8] + 0.3 + i * 0.35,
                 bg=(28, 107, 58) if b == "Adopted!" else COBALT, size=32)
            fb = font(SANSB, 38)
            d.text((cx - d.textlength(b, font=fb) / 2, 775), b, font=fb, fill=INK)
            fc = font(SANS, 32)
            d.text((cx - d.textlength(c, font=fc) / 2, 828), c, font=fc, fill=MUTED)
            if i < 5:
                ax = cx + 235
                d.line([ax - 28, 520, ax + 28, 520], fill=COBALT + (255,), width=12)
                d.polygon([(ax + 28, 498), (ax + 66, 520), (ax + 28, 542)], fill=COBALT + (255,))
    elif t < s[11]:  # model intro: three heads + risk wall
        kinetic(d, "AI scores every listing.", 110, 140, 84, t, s[9] + 0.1, INK, 1400)
        heads = [("Listing data", "age · breed · health"), ("Rescuer's words", "description text model"),
                 ("The photo itself", "photo model · AUC 0.65 alone")]
        for i, (a, b) in enumerate(heads):
            tt = s[10] + i * 1.6 if t >= s[10] else s[9] + 1.2 + i * 0.5
            if card(d, 110 + i * 590, 300, 540, 190, t, tt) > 0.8:
                d.text((160 + i * 590, 335), a, font=font(SANSB, 46), fill=COBALT)
                d.text((160 + i * 590, 405), b, font=font(SANS, 34), fill=MUTED)
        for i in range(6):
            p = pop((t - s[9] - 0.6 - i * 0.25) / 0.6)
            if p > 0:
                paste_rot(im, sticker(i, 250, 300), 260 + i * 285, 720, angle=(-3 if i % 2 else 3),
                          scale=max(0.01, p))
                chip(d, 260 + i * 285, 545, f"risk {round(pets[i]['risk']*100)}%", t, s[9] + 1.0 + i * 0.25, size=28)
    elif t < s[13]:  # evidence bars
        kinetic(d, "Flagged pets really do wait.", 110, 140, 84, t, s[11] + 0.1, INK, 1500)
        if card(d, 110, 300, 1150, 430, t, s[11] + 0.5) > 0.8:
            d.text((170, 340), "Model's top-20% highest wait-risk", font=font(SANSB, 40), fill=INK)
            bw = 1000 * ease((t - s[11] - 0.9) / 1.4)
            d.rounded_rectangle([170, 410, 1170, 470], 30, fill=SAND2 + (255,))
            if bw > 60: d.rounded_rectangle([170, 410, 170 + bw * 0.787, 470], 30, fill=COBALT + (255,))
            d.text((170, 495), "78.7% wait 31+ days", font=font(BESLEY, 72), fill=COBALT)
            d.text((170, 600), "All pets (base rate)", font=font(SANSB, 40), fill=INK)
            bw2 = 1000 * ease((t - s[12] + 0.2) / 1.4) if t >= s[12] else 0
            d.rounded_rectangle([170, 665, 1170, 715], 25, fill=SAND2 + (255,))
            if bw2 > 60: d.rounded_rectangle([170, 665, 170 + bw2 * 0.497, 715], 25, fill=(150, 145, 130, 255))
            # base-rate label inside card right side
            d.text((880, 595), "49.7%", font=font(BESLEY, 54), fill=MUTED)
        if card(d, 1330, 300, 480, 430, t, s[11] + 1.2) > 0.8:
            d.text((1390, 345), "AUC", font=font(SANSB, 44), fill=MUTED)
            d.text((1385, 400), "0.729", font=font(BESLEY, 130), fill=COBALT)
            d.text((1390, 565), "5-fold CV", font=font(SANS, 36), fill=INK)
            d.text((1390, 615), "14,993 profiles", font=font(SANS, 36), fill=INK)
            d.text((1390, 665), "1.58x base rate", font=font(SANSB, 38), fill=(28, 107, 58))
        if t >= s[12] + 2.5:
            kinetic(d, "Money goes where the wait is.", 110, 800, 72, t, s[12] + 2.5, COBALT, 1500)
    elif t < s[17]:  # photo coach: real model score + enhance
        kinetic(d, "Part of the wait is presentation.", 110, 110, 76, t, s[13] + 0.1, INK, 1600)
        # original Grumpy (darkened to match low score story) left
        global _DARK, _BRIGHT
        try: st_dark = _DARK
        except NameError:
            st = sticker(4, 470, 540).copy(); enh_a = st.split()[3]
            rgb = Image.merge("RGB", st.split()[:3]).point(lambda v: int(v * 0.62))
            _DARK = rgb.convert("RGBA"); _DARK.putalpha(enh_a); st_dark = _DARK
            rgb2 = Image.merge("RGB", st.split()[:3]).point(lambda v: min(255, int(v * 1.18)))
            _BRIGHT = rgb2.convert("RGBA"); _BRIGHT.putalpha(enh_a)
        paste_rot(im, st_dark, 430, 610, angle=-2, scale=max(0.01, pop((t - s[13]) / 0.6)))
        chip(d, 430, 285, "Grumpy · original photo", t, s[13] + 0.8)
        if t >= s[14]:
            chip(d, 430, 905, "Photo score 40 / 100", t, s[14] + 1.2, bg=RED, size=36)
        # enhance button center
        if t >= s[15]:
            chip(d, 960, 520, "Enhance", t, s[15] + 0.8, size=44)
            p = ease((t - s[15] - 1.6) / 0.7)
            if p > 0:
                d.line([760, 680, 760 + 110 * p, 680], fill=COBALT + (255,), width=14)
                d.polygon([(870, 650), (920, 680), (870, 710)], fill=COBALT + (255,))
        # enhanced right, brighter
        if t >= s[15] + 1.8:
            st_bright = _BRIGHT
            paste_rot(im, st_bright, 1490, 610, angle=2,
                      scale=max(0.01, pop((t - s[15] - 1.8) / 0.6)))
            d = ImageDraw.Draw(im)
            chip(d, 1490, 285, "enhanced on-device", t, s[15] + 2.4, bg=(28, 107, 58))
            chip(d, 1490, 905, "Photo score 54 / 100  (+14)", t, s[15] + 3.4, bg=(28, 107, 58), size=36)
        if t >= s[16]:
            chip(d, 960, 780, "Enhancement only · hash in ledger", t, s[16] + 0.2, bg=COBALT, size=32)
    elif t < s[18]:  # share card
        kinetic(d, "Sponsors bring their friends in.", 110, 130, 80, t, s[17] + 0.1, INK, 1600)
        if card(d, 620, 250, 680, 640, t, s[17] + 0.5, fill=WHITE) > 0.97:
            paste_rot(im, sticker(0, 420, 400), 960, 510, angle=-2, scale=1.0)
            d = ImageDraw.Draw(im)
            txt = "I'm fostering Bb Girl from afar"
            f = font(SANSB, 40); d.text(((W - d.textlength(txt, font=f)) / 2, 765), txt, font=f, fill=INK)
            txt2 = "RM15/month · until she's home"
            f2 = font(SANS, 36); d.text(((W - d.textlength(txt2, font=f2)) / 2, 822), txt2, font=f2, fill=COBALT)
        for i, (lab, cx) in enumerate([("Share", 300), ("Invite", 1620)]):
            p = pop((t - s[17] - 1.6 - i * 0.6) / 0.6)
            if p > 0:
                chip(d, cx, 570, lab, t, s[17] + 1.6 + i * 0.6, size=36)
    elif t < s[23]:  # proof of care ledger
        kinetic(d, "Proof of Care: a verifiable ledger.", 110, 120, 76, t, s[18] + 0.1, INK, 1650)
        rows = [("2026-12-20", "Aina R.", "Bb Girl", 15, "a3f9c1e7b2"),
                ("2026-12-21", "Daniel T.", "Boy Boy", 30, "7b2d04f9aa"),
                ("2026-12-22", "Mei L.", "Simone", 15, "c81e55d013"),
                ("2026-12-23", "Sarah K.", "Lanky", 50, "09fa3c77e1"),
                ("2026-12-24", "Raj P.", "Grumpy", 15, "e4b6902cd8")]
        tampered = t >= s[21] + 1.2
        if card(d, 110, 250, 1700, 480, t, s[18] + 0.4, fill=CREAM) > 0.8:
            cols = [(170, "Date"), (430, "Sponsor"), (760, "Pet"), (1080, "Amount"), (1330, "Record hash")]
            for x, htxt in cols: d.text((x, 285), htxt, font=font(SANSB, 34), fill=MUTED)
            for i, (dt, sp, pet, amt, hh) in enumerate(rows):
                ry = 355 + i * 72
                p = ease((t - s[19] - i * 0.45) / 0.4) if t >= s[19] else ease((t - s[18] - 0.8 - i * 0.3) / 0.4)
                if p <= 0: continue
                if tampered and i == 2:
                    d.rounded_rectangle([145, ry - 8, 1775, ry + 56], 16, fill=(246, 214, 210, 255))
                col = RED if (tampered and i == 2) else INK
                amt_txt = "RM150/mo" if (tampered and i == 2) else f"RM{amt}/mo"
                d.text((170, ry), dt, font=font(SANS, 36), fill=col)
                d.text((430, ry), sp, font=font(SANS, 36), fill=col)
                d.text((760, ry), pet, font=font(SANSB, 36), fill=col)
                d.text((1080, ry), amt_txt, font=font(SANSB, 36), fill=col)
                d.text((1330, ry), hh + "…", font=font(SANS, 34), fill=MUTED if not (tampered and i == 2) else RED)
        # verify button + status banner
        if t >= s[20]:
            chip(d, 420, 815, "Verify the chain", t, s[20] + 0.4, size=36)
        if s[20] + 1.4 <= t < s[21] + 1.2:
            chip(d, 1150, 815, "Chain intact — all records verified", t, s[20] + 1.4, bg=(28, 107, 58), size=34)
        if tampered:
            chip(d, 1180, 815, "Chain broken at record 3 — altered!", t, s[21] + 1.6, bg=RED, size=34)
        if t >= s[22]:
            kinetic(d, "No crypto. Just proof.", 110, 862, 54, t, s[22] + 0.3, COBALT, 1200)
    elif t < s[25]:  # cost
        kinetic(d, "Cheap to run. Rescuers keep the money.", 110, 130, 76, t, s[23] + 0.1, INK, 1700)
        costs = [("Static hosting", "$0"), ("On-device AI (Photo Coach)", "$0"),
                 ("Ledger verification", "$0"), ("Daily hash anchoring", "cents")]
        for i, (a, b) in enumerate(costs):
            tt = s[23] + 0.8 + i * 0.7
            if card(d, 110, 280 + i * 135, 1050, 112, t, tt) > 0.8:
                d.text((170, 312 + i * 135), a, font=font(SANS, 40), fill=INK)
                f = font(SANSB, 44); d.text((1100 - d.textlength(b, font=f), 308 + i * 135), b, font=f, fill=COBALT)
        if card(d, 1240, 280, 570, 520, t, s[24] + 0.3, fill=COBALT) > 0.8:
            d.text((1310, 330), "under", font=font(SANSB, 44), fill=(200, 214, 245))
            d.text((1305, 385), "$1", font=font(BESLEY, 190), fill=WHITE)
            d.text((1310, 620), "per 1,000 users", font=font(SANSB, 48), fill=WHITE)
            d.text((1310, 690), "per month", font=font(SANS, 38), fill=(200, 214, 245))

    d = ImageDraw.Draw(im)
    subtitle(d, t)
    return im

def main():
    out = os.path.join(BASE, "untilhome-demo-v2-raw.mp4")
    frames = int(TOTAL * FPS)
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "18", "-pix_fmt", "yuv420p", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(frames):
        im = scene(i / FPS).convert("RGBA")
        proc.stdin.write(im.tobytes())
        if i % 150 == 0: print(i, "/", frames, flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out)
    json.dump({"starts": starts, "vo_end": VO_END, "total": TOTAL, "speed": SPEED, "gap": GAP},
              open(os.path.join(BASE, "assets/timeline_v2.json"), "w"))

if __name__ == "__main__":
    main()
