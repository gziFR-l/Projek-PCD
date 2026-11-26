"""
Replikasi Adaptive Gaussian Notch Filter untuk Reduksi Noise Periodik pada Citra Berwarna:
Perbandingan Ruang Warna RGB dan YCbCr

Paper acuan (direplikasi):
  P. Moallem, M. Masoumzadeh, M. Habibi, "A novel adaptive Gaussian restoration filter
  for reducing periodic noises in digital image", Signal, Image and Video Processing,
  9:1179-1191, 2015.  doi:10.1007/s11760-013-0560-0
Metode pembanding dari:
  I. Aizenberg, C. Butakoff, "A windowed Gaussian notch filter for quasi-periodic noise
  removal", Image and Vision Computing, 26:1347-1353, 2008.

PYTHON MURNI: tanpa NumPy, SciPy, OpenCV, scikit-image, Pillow, matplotlib.
Hanya modul bawaan Python: math, zlib, struct, csv, os, sys, time, glob, urllib.

Metode yang dibandingkan (semuanya bekerja pada spektrum Fourier):
  1. AGNF        : Adaptive Gaussian Notch Filter (Moallem dkk., 2015)  <- metode utama
  2. GNF         : Windowed Gaussian Notch Filter (Aizenberg & Butakoff, 2008)
  3. Mean-F      : Mean filter domain frekuensi   (Moallem pers. 3)
  4. Median-F    : Median filter domain frekuensi (Moallem pers. 2)
  5. Ideal, Butterworth, Gaussian notch reject filter (materi kuliah, D0 tetap)
Modifikasi kelompok: setiap metode dijalankan pada
  - mode RGB   : difilter per kanal R, G, B
  - mode YCbCr : hanya kanal Y yang difilter

Cara pakai:
  python3 agnf_replikasi.py --download   # unduh 24 citra Kodak lalu jalankan eksperimen
  python3 agnf_replikasi.py              # jalankan eksperimen (citra sudah ada di ./kodak)
  python3 agnf_replikasi.py --cepat      # uji cepat: 2 citra, 2 skenario noise
"""

import os
import sys
import csv
import glob
import math
import time
import zlib
import struct
import urllib.request

# ============================================================
# KONFIGURASI
# ============================================================
KODAK_DIR = "kodak"
OUTPUT_DIR = "hasil"
UKURAN = 256        # paper memakai citra 256 x 256

# --- Noise periodik dari paper (x, y = indeks piksel, sudut dalam radian) ---
def noise_eq14(x, y, A):   # Moallem pers. (14), amplitudo A divariasikan
    return A * (math.sin(8 * y) + math.sin(8 * x) + math.sin(5.25 * x + 5.25 * y) + math.sin(x + 5.25 * y))


def noise_N1(x, y):        # pers. (15)
    return 0.2 * (math.sin(1.8 * x + 1.8 * y) + math.sin(x + y) + math.sin(2.2 * x + 2.2 * y) +
                  math.sin(1.8 * x - 1.8 * y) + math.sin(x - y) + math.sin(2.2 * x - 2.2 * y))


def noise_N2(x, y):        # pers. (16)
    return 0.15 * (math.sin(0.5 * x - 0.5 * y) + math.sin(1.5 * x - 1.5 * y) + math.sin(2.5 * x - 2.5 * y))


def noise_N3(x, y):        # pers. (17)
    return 0.1 * (math.sin(2 * x + 2 * y) + math.sin(0.5 * x + 0.5 * y) + math.sin(3 * x) + math.sin(4 * y))


def noise_N4(x, y):        # pers. (18)
    return 0.05 * (math.sin(1.1 * x + 1.1 * y) + math.sin(1.5 * x) + math.sin(1.5 * y) + math.sin(1.1 * x - 1.1 * y))


EQ14_AMPLITUDES = [0.05, 0.10, 0.20, 0.30]
NOISE_SCENARIOS = ([("eq14", A, (lambda A: lambda x, y: noise_eq14(x, y, A))(A)) for A in EQ14_AMPLITUDES] +
                   [("N1", 0.20, noise_N1), ("N2", 0.15, noise_N2),
                    ("N3", 0.10, noise_N3), ("N4", 0.05, noise_N4)])

# --- Parameter metode pembanding (sesuai Moallem dkk., Bagian 4.1) ---
WIN_DETEKSI = 11        # jendela n x n untuk median, mean, dan GNF
THETA_MEDIAN = 6.0
THETA_MEAN = 5.0
THETA_GNF = 4.5
DELTA_MEAN = 100.0      # pembagi normalisasi mean filter
GNF_A, GNF_B, GNF_M = 1.0, 0.01, 7
RLF_HALF = 3            # daerah frekuensi rendah 7x7 yang tidak diubah (Aizenberg, 2008)

# --- Parameter AGNF ---
RING_WIDTH = 5          # lebar cincin (piksel)
N_SLICES = 12           # jumlah irisan per cincin
AGNF_A = 1.0            # asumsi: sama dengan GNF (paper tidak menyebut nilai A, B untuk AGNF)
AGNF_B = 0.01           # asumsi: sama dengan GNF, sehingga beda AGNF-GNF hanya pada sifat adaptifnya
AGNF_B_AIZENBERG = False  # True = pakai aturan Aizenberg (2008): B = 12.5 / m^2
AGNF_MAX_HALF = 15      # batas maksimum pertumbuhan region (jendela 31x31)

# --- Notch filter materi kuliah ---
D0_LIST = [3, 6]
BUTTER_ORDER = 2

MODES = ["RGB", "YCbCr"]


# ============================================================
# 1. BACA & TULIS PNG (manual dengan zlib)
# ============================================================
def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def read_png(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} bukan file PNG")
    pos, idat = 8, b""
    width = height = bit_depth = color_type = interlace = None
    while pos < len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos:pos + 8])
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or interlace != 0 or color_type not in (0, 2, 4, 6):
        raise ValueError("Hanya mendukung PNG 8-bit non-interlaced")
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    data = zlib.decompress(idat)
    stride = width * bpp
    prev = bytearray(stride)
    R, G, B = [], [], []
    i = 0
    for _ in range(height):
        ftype = data[i]
        line = bytearray(data[i + 1:i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b = prev[x]
            c = prev[x - bpp] if x >= bpp else 0
            if ftype == 1:
                line[x] = (line[x] + a) & 255
            elif ftype == 2:
                line[x] = (line[x] + b) & 255
            elif ftype == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif ftype == 4:
                line[x] = (line[x] + _paeth(a, b, c)) & 255
        prev = line
        if color_type in (0, 4):
            g = [line[x * bpp] / 255.0 for x in range(width)]
            R.append(g); G.append(g[:]); B.append(g[:])
        else:
            R.append([line[x * bpp] / 255.0 for x in range(width)])
            G.append([line[x * bpp + 1] / 255.0 for x in range(width)])
            B.append([line[x * bpp + 2] / 255.0 for x in range(width)])
    return R, G, B


def _to_byte(v):
    v = int(round(v * 255))
    return 0 if v < 0 else 255 if v > 255 else v


def write_png(path, R, G=None, B=None):
    height, width = len(R), len(R[0])
    gray = G is None
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            if gray:
                rows.append(_to_byte(R[y][x]))
            else:
                rows.extend((_to_byte(R[y][x]), _to_byte(G[y][x]), _to_byte(B[y][x])))

    def chunk(tag, payload):
        c = struct.pack(">I", len(payload)) + tag + payload
        return c + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0 if gray else 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
                chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))


# ============================================================
# 2. OPERASI MATRIKS DASAR
# ============================================================
def zeros(h, w, v=0.0):
    return [[v] * w for _ in range(h)]


def transpose(m):
    return [list(col) for col in zip(*m)]


def clip01(m):
    return [[0.0 if v < 0 else 1.0 if v > 1 else v for v in row] for row in m]


def crop_resize(ch, size):
    """Potong tengah menjadi persegi, lalu perkecil dengan rata-rata blok."""
    h, w = len(ch), len(ch[0])
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    sq = [row[left:left + s] for row in ch[top:top + s]]
    if s == size:
        return sq
    out = zeros(size, size)
    scale = s / size
    for y in range(size):
        y0, y1 = int(y * scale), max(int((y + 1) * scale), int(y * scale) + 1)
        for x in range(size):
            x0, x1 = int(x * scale), max(int((x + 1) * scale), int(x * scale) + 1)
            total = 0.0
            for yy in range(y0, y1):
                r = sq[yy]
                for xx in range(x0, x1):
                    total += r[xx]
            out[y][x] = total / ((y1 - y0) * (x1 - x0))
    return out


def integral_image(m):
    h, w = len(m), len(m[0])
    S = [[0.0] * (w + 1) for _ in range(h + 1)]
    for y in range(h):
        acc = 0.0
        row, Sy, Sy1 = m[y], S[y], S[y + 1]
        for x in range(w):
            acc += row[x]
            Sy1[x + 1] = Sy[x + 1] + acc
    return S


# ============================================================
# 3. FFT 2D (Cooley-Tukey radix-2)
# ============================================================
_plan_cache = {}


def _plan(n):
    if n not in _plan_cache:
        bits = n.bit_length() - 1
        rev = [int(format(i, f"0{bits}b")[::-1], 2) for i in range(n)]
        tw = [complex(math.cos(-2 * math.pi * k / n), math.sin(-2 * math.pi * k / n)) for k in range(n // 2)]
        _plan_cache[n] = (rev, tw)
    return _plan_cache[n]


def fft1d(a, inverse=False):
    n = len(a)
    if n & (n - 1):
        raise ValueError("Panjang FFT harus pangkat 2")
    rev, tw = _plan(n)
    if inverse:
        tw = [w.conjugate() for w in tw]
    a = [a[r] for r in rev]
    length = 2
    while length <= n:
        half, step = length // 2, n // length
        ws = tw[::step][:half]
        for start in range(0, n, length):
            for k in range(half):
                i = start + k
                u = a[i]
                v = a[i + half] * ws[k]
                a[i] = u + v
                a[i + half] = u - v
        length *= 2
    return a


def fft2d(m, inverse=False):
    rows = [fft1d(r, inverse) for r in m]
    out = transpose([fft1d(c, inverse) for c in transpose(rows)])
    if inverse:
        n = len(m) * len(m[0])
        out = [[v / n for v in row] for row in out]
    return out


def centered_fft(ch):
    """Spektrum terpusat: f(x,y) dikalikan (-1)^(x+y) sebelum FFT, DC berada di (M/2, N/2)."""
    return fft2d([[v if (x + y) % 2 == 0 else -v for x, v in enumerate(row)] for y, row in enumerate(ch)])


def inverse_centered_fft(F):
    g = fft2d(F, inverse=True)
    return [[(v.real if (x + y) % 2 == 0 else -v.real) for x, v in enumerate(row)] for y, row in enumerate(g)]


def amplitude(F):
    return [[abs(v) for v in row] for row in F]


def apply_mask(F, H):
    """Semua metode menghasilkan faktor pengali real H(u,v); fase spektrum tidak diubah."""
    return [[F[y][x] * H[y][x] for x in range(len(F[0]))] for y in range(len(F))]


# ============================================================
# 4. METODE PEMBANDING (Moallem pers. 2-7)
# ============================================================
def in_rlf(y, x, cy, cx):
    return abs(y - cy) <= RLF_HALF and abs(x - cx) <= RLF_HALF


def local_median_map(X, win=WIN_DETEKSI):
    """Median lokal n x n untuk setiap koefisien spektrum (dipakai Median-F dan GNF)."""
    h, w, r = len(X), len(X[0]), win // 2
    med = zeros(h, w)
    for y in range(h):
        rows = X[max(0, y - r):min(h, y + r + 1)]
        for x in range(w):
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            vals = []
            for row in rows:
                vals.extend(row[x0:x1])
            vals.sort()
            med[y][x] = vals[len(vals) // 2]
    return med


def mask_median_freq(X, med):
    """Pers. (2): jika X/median >= theta, ganti amplitudo dengan median lokal."""
    h, w = len(X), len(X[0])
    cy, cx = h // 2, w // 2
    H = zeros(h, w, 1.0)
    for y in range(h):
        for x in range(w):
            m = med[y][x]
            if m > 0 and not in_rlf(y, x, cy, cx) and X[y][x] / m >= THETA_MEDIAN:
                H[y][x] = m / X[y][x]
    return H


def mask_mean_freq(X, win=WIN_DETEKSI):
    """Pers. (3): mean lokal tanpa titik tengah; jika X/S >= theta, amplitudo dibagi delta."""
    h, w, r = len(X), len(X[0]), win // 2
    cy, cx = h // 2, w // 2
    S = integral_image(X)
    H = zeros(h, w, 1.0)
    for y in range(h):
        y0, y1 = max(0, y - r), min(h, y + r + 1)
        for x in range(w):
            if in_rlf(y, x, cy, cx):
                continue
            x0, x1 = max(0, x - r), min(w, x + r + 1)
            n = (y1 - y0) * (x1 - x0) - 1
            s = (S[y1][x1] - S[y0][x1] - S[y1][x0] + S[y0][x0] - X[y][x]) / n
            if s > 0 and X[y][x] / s >= THETA_MEAN:
                H[y][x] = 1.0 / DELTA_MEAN
    return H


def gaussian_window(m, A, B):
    """Pers. (6): G(x,y) = 1 - A*exp(-B(x^2+y^2)) pada jendela m x m."""
    r = m // 2
    return [[1.0 - A * math.exp(-B * (dx * dx + dy * dy)) for dx in range(-r, r + 1)] for dy in range(-r, r + 1)]


def stamp_window(H, cy, cx, G):
    """Kalikan jendela G ke H dengan pusat (cy, cx) - perkalian Hadamard pers. (5)."""
    h, w, r = len(H), len(H[0]), len(G) // 2
    for dy in range(-r, r + 1):
        y = cy + dy
        if 0 <= y < h:
            Hy, Gy = H[y], G[dy + r]
            for dx in range(-r, r + 1):
                x = cx + dx
                if 0 <= x < w:
                    Hy[x] *= Gy[dx + r]


def mask_gnf(X, med):
    """Pers. (4)-(7): GNF berjendela (Aizenberg & Butakoff, 2008)."""
    h, w = len(X), len(X[0])
    cy, cx = h // 2, w // 2
    H = zeros(h, w, 1.0)
    G = gaussian_window(GNF_M, GNF_A, GNF_B)
    n_peaks = 0
    for y in range(h):
        for x in range(w):
            m = med[y][x]
            if m > 0 and not in_rlf(y, x, cy, cx) and X[y][x] / m >= THETA_GNF:
                stamp_window(H, y, x, G)
                n_peaks += 1
    return H, n_peaks


# ============================================================
# 5. AGNF - ADAPTIVE GAUSSIAN NOTCH FILTER (Moallem dkk., Bagian 3)
# ============================================================
def find_r_lfr(X):
    """Bagian 3.1: cincin selebar 5 piksel, tiap cincin dibagi 12 irisan. Ambil rata-rata irisan
    terbesar per cincin; R_LFR = jari-jari minimum lokal pertama dari kurva tersebut."""
    h, w = len(X), len(X[0])
    cy, cx = h // 2, w // 2
    n_rings = min(cy, cx) // RING_WIDTH
    sums = [[0.0] * N_SLICES for _ in range(n_rings)]
    counts = [[0] * N_SLICES for _ in range(n_rings)]
    for y in range(h):
        for x in range(w):
            d = math.hypot(y - cy, x - cx)
            k = int(d // RING_WIDTH)
            if k >= n_rings:
                continue
            ang = math.atan2(y - cy, x - cx) % (2 * math.pi)
            s = min(int(ang / (2 * math.pi) * N_SLICES), N_SLICES - 1)
            sums[k][s] += X[y][x]
            counts[k][s] += 1
    profile = [max(sums[k][s] / counts[k][s] for s in range(N_SLICES) if counts[k][s] > 0)
               for k in range(n_rings)]
    for k in range(1, n_rings - 1):
        if profile[k] < profile[k - 1] and profile[k] <= profile[k + 1]:
            return (k + 1) * RING_WIDTH, profile
    return 2 * RING_WIDTH, profile          # cadangan jika tidak ada minimum lokal


def detect_centers_agnf(X):
    """Pers. (8)-(9): threshold adaptif Ath = (Amax + Amean)/2, lalu ambil pusat tiap kelompok."""
    h, w = len(X), len(X[0])
    cy, cx = h // 2, w // 2
    r_lfr, _ = find_r_lfr(X)
    R = max(math.hypot(h / 2, w / 4), math.hypot(h / 4, w / 2))
    a_max, corner_sum, corner_n = 0.0, 0.0, 0
    for y in range(h):
        for x in range(w):
            d = math.hypot(y - cy, x - cx)
            if d > r_lfr and X[y][x] > a_max:
                a_max = X[y][x]
            if d > R:
                corner_sum += X[y][x]
                corner_n += 1
    a_mean = corner_sum / corner_n
    a_th = (a_max + a_mean) / 2

    cand = [[X[y][x] > a_th and math.hypot(y - cy, x - cx) > r_lfr for x in range(w)] for y in range(h)]
    seen = [[False] * w for _ in range(h)]
    centers = []
    for y in range(h):
        for x in range(w):
            if cand[y][x] and not seen[y][x]:
                stack, best = [(y, x)], (y, x)
                seen[y][x] = True
                while stack:
                    py, px = stack.pop()
                    if X[py][px] > X[best[0]][best[1]]:
                        best = (py, px)
                    for ny in (py - 1, py, py + 1):
                        for nx in (px - 1, px, px + 1):
                            if 0 <= ny < h and 0 <= nx < w and cand[ny][nx] and not seen[ny][nx]:
                                seen[ny][nx] = True
                                stack.append((ny, nx))
                centers.append(best)
    return centers, dict(r_lfr=r_lfr, a_th=a_th, a_max=a_max, a_mean=a_mean)


def region_grow(X, cy, cx):
    """Bagian 3.1 & Gbr. 7: bandingkan sel cincin luar (jendela lebih besar) dengan sel
    terdekat di tepi jendela lebih kecil. Jika > setengah sel luar lebih kecil dari pasangannya,
    sel tersebut dianggap noise dan jendela diperbesar. Hasil: ukuran jendela m (ganjil)."""
    h, w = len(X), len(X[0])
    r = 1                                     # mulai dari jendela 3x3
    while r < AGNF_MAX_HALF:
        R = r + 1
        total = noisy = 0
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                if max(abs(dy), abs(dx)) != R:
                    continue                  # hanya sel pada cincin luar
                oy, ox = cy + dy, cx + dx
                py = cy + max(-r, min(r, dy))  # pasangan di tepi jendela kecil
                px = cx + max(-r, min(r, dx))
                if not (0 <= oy < h and 0 <= ox < w and 0 <= py < h and 0 <= px < w):
                    continue
                total += 1
                if X[oy][ox] < X[py][px]:
                    noisy += 1
        if total == 0 or noisy <= total / 2:
            break
        r += 1
    return 2 * (r + 1) + 1                    # jendela terakhir yang dibandingkan


def mask_agnf(X, centers):
    """Bagian 3.2: Gaussian notch pada setiap pusat noise dengan ukuran jendela m hasil region growing."""
    h, w = len(X), len(X[0])
    H = zeros(h, w, 1.0)
    sizes = []
    for (cy, cx) in centers:
        m = region_grow(X, cy, cx)
        sizes.append(m)
        B = 12.5 / (m * m) if AGNF_B_AIZENBERG else AGNF_B
        stamp_window(H, cy, cx, gaussian_window(m, AGNF_A, B))
    return H, sizes


# ============================================================
# 6. NOTCH FILTER MATERI KULIAH (Ideal, Butterworth, Gaussian)
# ============================================================
def mask_textbook_notch(h, w, centers, kind, D0, n=BUTTER_ORDER):
    """H = perkalian highpass filter yang dipusatkan di setiap pusat noise (hasil deteksi AGNF)."""
    H = zeros(h, w, 1.0)
    for (sy, sx) in centers:
        for u in range(h):
            du2 = (u - sy) ** 2
            row = H[u]
            for v in range(w):
                D2 = du2 + (v - sx) ** 2
                if kind == "Ideal":
                    hk = 0.0 if D2 <= D0 * D0 else 1.0
                elif kind == "Butterworth":
                    hk = 0.0 if D2 == 0 else 1.0 / (1.0 + (D0 * D0 / D2) ** n)
                else:
                    hk = 1.0 - math.exp(-D2 / (2.0 * D0 * D0))
                row[v] *= hk
    return H


# ============================================================
# 7. RUANG WARNA (ITU-R BT.601)
# ============================================================
def rgb_to_ycbcr(R, G, B):
    h, w = len(R), len(R[0])
    Y, Cb, Cr = zeros(h, w), zeros(h, w), zeros(h, w)
    for y in range(h):
        for x in range(w):
            r, g, b = R[y][x], G[y][x], B[y][x]
            Y[y][x] = 0.299 * r + 0.587 * g + 0.114 * b
            Cb[y][x] = 0.5 - 0.168736 * r - 0.331264 * g + 0.5 * b
            Cr[y][x] = 0.5 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return Y, Cb, Cr


def ycbcr_to_rgb(Y, Cb, Cr):
    h, w = len(Y), len(Y[0])
    R, G, B = zeros(h, w), zeros(h, w), zeros(h, w)
    for y in range(h):
        for x in range(w):
            yy, cb, cr = Y[y][x], Cb[y][x] - 0.5, Cr[y][x] - 0.5
            R[y][x] = yy + 1.402 * cr
            G[y][x] = yy - 0.344136 * cb - 0.714136 * cr
            B[y][x] = yy + 1.772 * cb
    return R, G, B


# ============================================================
# 8. METRIK EVALUASI (Moallem pers. 10-13, ditambah PSNR)
# ============================================================
def metrics(orig, result):
    """orig/result: tuple 3 kanal bernilai 0-1. MAE, STD, SSIM dihitung pada skala 0-255
    seperti paper, lalu dirata-rata untuk ketiga kanal."""
    L = 255.0
    C1, C2 = (0.05 * L) ** 2, (0.05 * L) ** 2          # K1 = K2 = 0.05 (paper)
    mae_c, std_c, ssim_c, se_total, n_total = [], [], [], 0.0, 0
    for a, b in zip(orig, result):
        xs = [v * L for row in a for v in row]
        ys = [v * L for row in b for v in row]
        n = len(xs)
        diffs = [abs(p - q) for p, q in zip(xs, ys)]
        mae = sum(diffs) / n
        std = math.sqrt(sum((d - mae) ** 2 for d in diffs) / n)
        mx, my = sum(xs) / n, sum(ys) / n
        vx = sum((p - mx) ** 2 for p in xs) / (n - 1)
        vy = sum((q - my) ** 2 for q in ys) / (n - 1)
        cxy = sum((p - mx) * (q - my) for p, q in zip(xs, ys)) / (n - 1)
        ssim = ((2 * mx * my + C1) * (2 * cxy + C2)) / ((mx * mx + my * my + C1) * (vx + vy + C2))
        mae_c.append(mae); std_c.append(std); ssim_c.append(ssim)
        se_total += sum((p - q) ** 2 for p, q in zip(xs, ys))
        n_total += n
    mse = se_total / n_total
    psnr = float("inf") if mse == 0 else 10 * math.log10(L * L / mse)
    return dict(mae=sum(mae_c) / 3, std=sum(std_c) / 3, ssim=sum(ssim_c) / 3, psnr=psnr)


# ============================================================
# 9. MENJALANKAN SEMUA METODE PADA SATU CITRA BERNOISE
# ============================================================
def run_methods(noisy, mode):
    """Mengembalikan {nama_metode: (citra_hasil, waktu_ms, info)}."""
    if mode == "RGB":
        planes, base = list(noisy), None
    else:
        base = rgb_to_ycbcr(*noisy)
        planes = [base[0]]

    names = ["AGNF", "GNF", "Mean-F", "Median-F"] + \
            [f"{k}-D0={d}" for k in ("Ideal", "Butterworth", "Gaussian") for d in D0_LIST]
    outs = {n: [] for n in names}
    times = {n: 0.0 for n in names}
    info = {n: 0 for n in names}

    for p in planes:
        t = time.perf_counter()
        F = centered_fft(p)
        X = amplitude(F)
        t_fft = time.perf_counter() - t

        def finish(name, H, t_extra):
            t1 = time.perf_counter()
            outs[name].append(inverse_centered_fft(apply_mask(F, H)))
            times[name] += t_fft + t_extra + (time.perf_counter() - t1)

        # AGNF (deteksi adaptif + region growing)
        t = time.perf_counter()
        centers, _ = detect_centers_agnf(X)
        t_detect = time.perf_counter() - t
        t = time.perf_counter()
        H, sizes = mask_agnf(X, centers)
        finish("AGNF", H, t_detect + time.perf_counter() - t)
        info["AGNF"] += len(centers)

        # Median lokal dipakai bersama oleh Median-F dan GNF (waktunya dihitung di keduanya)
        t = time.perf_counter()
        med = local_median_map(X)
        t_med = time.perf_counter() - t

        t = time.perf_counter()
        H = mask_median_freq(X, med)
        finish("Median-F", H, t_med + time.perf_counter() - t)

        t = time.perf_counter()
        H, npk = mask_gnf(X, med)
        finish("GNF", H, t_med + time.perf_counter() - t)
        info["GNF"] += npk

        t = time.perf_counter()
        H = mask_mean_freq(X)
        finish("Mean-F", H, time.perf_counter() - t)

        # Notch materi kuliah memakai pusat noise hasil deteksi AGNF
        for kind in ("Ideal", "Butterworth", "Gaussian"):
            for d in D0_LIST:
                t = time.perf_counter()
                H = mask_textbook_notch(len(X), len(X[0]), centers, kind, d)
                finish(f"{kind}-D0={d}", H, t_detect + time.perf_counter() - t)
                info[f"{kind}-D0={d}"] += len(centers)

    results = {}
    for n in names:
        t = time.perf_counter()
        if mode == "RGB":
            rgb = outs[n]
        else:
            rgb = ycbcr_to_rgb(outs[n][0], base[1], base[2])
        rgb = tuple(clip01(c) for c in rgb)
        results[n] = (rgb, (times[n] + time.perf_counter() - t) * 1000, info[n])
    return results


# ============================================================
# 10. EKSPERIMEN
# ============================================================
def download_kodak():
    os.makedirs(KODAK_DIR, exist_ok=True)
    for i in range(1, 25):
        name = f"kodim{i:02d}.png"
        path = os.path.join(KODAK_DIR, name)
        if not os.path.exists(path):
            print("Mengunduh", name)
            urllib.request.urlretrieve(f"https://r0k.us/graphics/kodak/kodak/{name}", path)


def load_images(limit=None):
    files = sorted(glob.glob(os.path.join(KODAK_DIR, "*.png")))
    if not files:
        sys.exit(f"Tidak ada citra di folder '{KODAK_DIR}'. Jalankan dengan --download")
    images = {}
    for f in files[:limit]:
        name = os.path.splitext(os.path.basename(f))[0]
        print("Membaca", name)
        images[name] = tuple(crop_resize(ch, UKURAN) for ch in read_png(f))
    return images


def make_noise(fn):
    return [[fn(x, y) for x in range(UKURAN)] for y in range(UKURAN)]


def add_noise(img, noise):
    """Noise yang sama ditambahkan ke ketiga kanal; tidak di-clip agar tetap sinus murni."""
    return tuple([[ch[y][x] + noise[y][x] for x in range(UKURAN)] for y in range(UKURAN)] for ch in img)


FIELDS = ["image", "noise", "amplitude", "mode", "method", "mae", "std", "ssim", "psnr", "time_ms", "peaks"]


def run(quick=False):
    scenarios = NOISE_SCENARIOS
    if quick:
        scenarios = [s for s in NOISE_SCENARIOS if (s[0], s[1]) in (("eq14", 0.10), ("N1", 0.20))]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    images = load_images(limit=2 if quick else None)
    rows = []
    total, step, t0 = len(images) * len(scenarios), 0, time.time()

    with open(os.path.join(OUTPUT_DIR, "hasil_lengkap.csv"), "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=FIELDS)
        writer.writeheader()

        def record(**r):
            r = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            rows.append(r)
            writer.writerow(r)
            fcsv.flush()

        for name, img in images.items():
            for (nname, amp, fn) in scenarios:
                step += 1
                noisy = add_noise(img, make_noise(fn))
                m = metrics(img, tuple(clip01(c) for c in noisy))
                record(image=name, noise=nname, amplitude=amp, mode="-", method="Noisy",
                       time_ms=0.0, peaks=0, **m)
                for mode in MODES:
                    for meth, (out, ms, pk) in run_methods(noisy, mode).items():
                        record(image=name, noise=nname, amplitude=amp, mode=mode, method=meth,
                               time_ms=ms, peaks=pk, **metrics(img, out))
                el = time.time() - t0
                print(f"[{step}/{total}] {name} | {nname} A={amp} | {el / 60:.1f} mnt, "
                      f"sisa ~{el / step * (total - step) / 60:.1f} mnt")

    summarize(rows)
    save_examples(images)
    print(f"\nSelesai. Semua hasil ada di folder '{OUTPUT_DIR}/'")


def summarize(rows):
    def mean_by(keys, fname, filt=lambda r: True):
        groups = {}
        for r in rows:
            if filt(r):
                groups.setdefault(tuple(r[k] for k in keys), []).append(r)
        with open(os.path.join(OUTPUT_DIR, fname), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(keys) + ["mae", "std", "ssim", "psnr", "time_ms", "n"])
            for k in sorted(groups, key=str):
                g = groups[k]
                w.writerow(list(k) + [round(sum(r[c] for r in g) / len(g), 4)
                                      for c in ("mae", "std", "ssim", "psnr", "time_ms")] + [len(g)])
        return groups

    g = mean_by(["mode", "method"], "ringkasan_metode.csv")
    mean_by(["noise", "amplitude", "mode", "method"], "ringkasan_per_noise.csv")
    mean_by(["amplitude", "mode", "method"], "ringkasan_amplitudo_eq14.csv", lambda r: r["noise"] == "eq14")

    print("\n=== Rata-rata seluruh citra & skenario noise ===")
    print(f"{'Mode':<7}{'Metode':<18}{'MAE':>8}{'STD':>8}{'SSIM':>8}{'PSNR':>8}{'ms':>9}")
    for k in sorted(g, key=str):
        grp = g[k]
        avg = lambda c: sum(r[c] for r in grp) / len(grp)
        print(f"{k[0]:<7}{k[1]:<18}{avg('mae'):>8.3f}{avg('std'):>8.3f}{avg('ssim'):>8.4f}"
              f"{avg('psnr'):>8.2f}{avg('time_ms'):>9.1f}")


def save_examples(images):
    folder = os.path.join(OUTPUT_DIR, "contoh")
    os.makedirs(folder, exist_ok=True)
    name = next(iter(images))
    img = images[name]
    noisy = add_noise(img, make_noise(lambda x, y: noise_eq14(x, y, 0.10)))
    write_png(os.path.join(folder, f"01_asli_{name}.png"), *img)
    write_png(os.path.join(folder, "02_noisy_eq14_A0.10.png"), *(clip01(c) for c in noisy))

    Y = rgb_to_ycbcr(*noisy)[0]
    X = amplitude(centered_fft(Y))
    lg = [[math.log1p(v) for v in row] for row in X]
    mx = max(max(r) for r in lg)
    write_png(os.path.join(folder, "03_spektrum_Y.png"), [[v / mx for v in r] for r in lg])
    centers, _ = detect_centers_agnf(X)
    H, _ = mask_agnf(X, centers)
    write_png(os.path.join(folder, "04_mask_AGNF.png"), H)

    for mode in MODES:
        for meth, (out, _, _) in run_methods(noisy, mode).items():
            write_png(os.path.join(folder, f"05_{mode}_{meth}.png"), *out)
    print(f"Gambar contoh disimpan di '{folder}/'")


if __name__ == "__main__":
    if "--download" in sys.argv:
        download_kodak()
    run(quick="--cepat" in sys.argv)
