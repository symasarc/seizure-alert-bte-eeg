import sys
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "images"
BG = (0x2C, 0x6A, 0xC4, 255)
SIZE = 1024
SS = 4
S = SIZE * SS


def bez(p0, p1, p2, p3, n=60):
    pts = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        pts.append((
            u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
            u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1],
        ))
    return pts


def sc(pts):
    return [(x * SS, y * SS) for x, y in pts]


def circle(d, c, r):
    d.ellipse([(c[0] - r) * SS, (c[1] - r) * SS, (c[0] + r) * SS, (c[1] + r) * SS], fill=255)


def bell_mask():
    m = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(m)
    cx = 512
    right = bez((cx + 185, 420), (cx + 185, 480), (cx + 182, 530), (cx + 178, 570))
    right += bez((cx + 178, 570), (cx + 172, 610), (cx + 215, 625), (cx + 240, 640))[1:]
    left = [(2 * cx - x, y) for x, y in right]
    d.polygon(sc(left + right[::-1]), fill=255)
    circle(d, (cx, 420), 185)
    circle(d, (cx, 222), 30)
    d.rounded_rectangle([(cx - 262) * SS, 628 * SS, (cx + 262) * SS, 672 * SS], radius=22 * SS, fill=255)
    circle(d, (cx, 716), 40)
    return m


def wave_mask():
    m = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(m)
    y0, k = 500, 1.25
    rel = [(-270, 0), (-170, 0), (-140, -26), (-108, 26), (-80, 0), (-38, 0),
           (-4, -100), (32, 100), (68, -50), (92, 0), (140, 0),
           (166, -26), (192, 26), (220, 0), (270, 0)]
    pts = [(512 + x, y0 + y * k) for x, y in rel]
    p = sc(pts)
    w = 28 * SS
    d.line(p, fill=255, width=w, joint="curve")
    for x, y in (p[0], p[-1]):
        d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=255)
    return m


def artwork_alpha():
    b, w = bell_mask(), wave_mask()
    inside = ImageChops.multiply(b, w)
    return ImageChops.subtract(ImageChops.lighter(b, w), inside)


def down(img):
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def white_layer(alpha):
    img = Image.new("RGBA", (S, S), (255, 255, 255, 0))
    img.putalpha(alpha)
    return down(img)


def main():
    alpha = artwork_alpha()
    fg = white_layer(alpha)
    bg = Image.new("RGBA", (SIZE, SIZE), BG)
    icon = bg.copy()
    icon.alpha_composite(fg)
    icon.convert("RGB").save(OUT / "icon.png")
    fg.save(OUT / "android-icon-foreground.png")
    fg.save(OUT / "android-icon-monochrome.png")
    Image.new("RGBA", (SIZE, SIZE), BG).save(OUT / "android-icon-background.png")
    fg.save(OUT / "splash-icon.png")
    fav = icon.resize((48, 48), Image.LANCZOS)
    fav.convert("RGB").save(OUT / "favicon.png")

    if len(sys.argv) > 1:
        t = 256
        sheet = Image.new("RGB", (t * 3 + 80, t + 40), (200, 200, 205))
        sheet.paste(icon.resize((t, t), Image.LANCZOS).convert("RGB"), (20, 20))
        ad = bg.copy()
        ad.alpha_composite(fg)
        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, S - 1, S - 1], fill=255)
        ad.putalpha(down(Image.merge("RGBA", [mask] * 4)).split()[0])
        sheet.paste(ad.resize((t, t), Image.LANCZOS), (40 + t, 20), ad.resize((t, t), Image.LANCZOS))
        dark = Image.new("RGBA", (SIZE, SIZE), (30, 32, 38, 255))
        dark.alpha_composite(fg)
        sheet.paste(dark.resize((t, t), Image.LANCZOS).convert("RGB"), (60 + 2 * t, 20))
        sheet.save(sys.argv[1])


if __name__ == "__main__":
    main()
