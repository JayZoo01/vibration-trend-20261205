"""Vibration trend classification and onset estimation.

Log-amplitude, median-robust pipeline:
  1. peel the low inactive "floor" cluster (tight, gapped, interleaved/low),
  2. drop isolated glitches,
  3. rules A/B (active count / active span) -> insufficient_data,
  4. bump detector (peak + recovery) -> spike_recovery,
  5. two-line change-point fit (prefix sums, O(n)) -> change region + shape,
  6. local sharp-edge split -> exact onset for step / spike,
  7. rise onset = average of the upper-level-track split and the
     transition-zone departure estimate (the two biases oppose),
  8. rule C (short elevated tail) -> insufficient_data, else no_change.
Stdlib only. Deterministic. O(n log n).
"""
import json
import math
import os

GAP = 0.4          # min log gap separating the floor cluster
TIGHT = 1.1        # max log range of a floor cluster
STEP_MIN = 0.14    # min log level jump that counts as a change
RISE_MIN = 0.25    # min log end-vs-onset rise for sustained_rise
SPIKE_MIN = 0.25   # min log bump elevation for spike_recovery


def med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pct(a, q):
    s = sorted(a)
    if not s:
        return 0.0
    return s[min(len(s) - 1, int(q * len(s)))]


def peel_floor(t, y):
    """Return indices of active readings (floor cluster removed)."""
    s = sorted(y)
    n = len(s)
    best = None
    for k in range(1, n - 4):
        g = s[k + 1] - s[k]
        if g < GAP:
            continue
        # tightness of the low cluster, trimming its single lowest value
        # (one glitched floor reading must not veto the whole cluster)
        if s[k] - s[1] > TIGHT:
            continue
        if best is None or g > best[0]:
            best = (g, k)
    if best is None:
        return list(range(n))
    thr = s[best[1]]
    lo = [i for i, v in enumerate(y) if v <= thr]
    hi = [i for i, v in enumerate(y) if v > thr]
    if len(hi) < 5 or len(lo) < 2:
        return list(range(n))
    lo_t = [t[i] for i in lo]
    hi_t = [t[i] for i in hi]
    # Robust interleaving: a substantial share of each cluster's readings
    # must fall inside the other cluster's core time span. A single noisy
    # reading must not fake an overlap (that let a rise's baseline pass
    # as "floor" in testing).
    lo_a, lo_b = pct(lo_t, 0.1), pct(lo_t, 0.9)
    hi_a, hi_b = pct(hi_t, 0.1), pct(hi_t, 0.9)
    f_hi_in_lo = sum(1 for x in hi_t if lo_a <= x <= lo_b) / len(hi_t)
    f_lo_in_hi = sum(1 for x in lo_t if hi_a <= x <= hi_b) / len(lo_t)
    interleaved = f_hi_in_lo >= 0.25 and f_lo_in_hi >= 0.25
    hi_span = max(hi_t) - min(hi_t)
    hi_real = len(hi) >= 5 and hi_span >= 7.0
    lo_center = med([y[i] for i in lo])
    # Reject the floor hypothesis only when the low cluster looks like a
    # genuine pre-change active level: not interleaved, a real segment
    # above it, and not absolutely low (floor values are ~0.02-0.11).
    if (not interleaved) and hi_real and lo_center > -2.0:
        return list(range(n))
    return hi


def drop_glitches(t, y):
    """Drop isolated readings far from a rolling median of neighbours."""
    n = len(y)
    if n < 7:
        return list(range(n))
    keep = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        neigh = [y[j] for j in range(lo, hi) if j != i]
        if abs(y[i] - med(neigh)) > 0.8:
            continue
        keep.append(i)
    return keep if len(keep) >= 4 else list(range(n))


def prefix(t, y):
    n = len(t)
    out = []
    for arr in ([1.0] * n, t, [x * x for x in t], y,
                [t[i] * y[i] for i in range(n)], [v * v for v in y]):
        s = [0.0] * (n + 1)
        for i, v in enumerate(arr):
            s[i + 1] = s[i] + v
        out.append(s)
    return out


def seg(p, a, b):
    return tuple(x[b] - x[a] for x in p)


def line_sse(s):
    n, st, stt, sy, sty, syy = s
    den = n * stt - st * st
    b = (n * sty - st * sy) / den if den > 1e-12 else 0.0
    a = (sy - b * st) / n
    return max(syy - a * sy - b * sty, 0.0), a, b


def best_split(t, y):
    """Best two-line split; returns (k, sse, a1, b1, a2, b2) or None
    (k = first index of the post segment). Segment sums are inlined:
    the tuple-building version cost ~40% of runtime at n=30000."""
    n = len(t)
    p1, pt, ptt, py, pty, pyy = prefix(t, y)
    tot_y, tot_t, tot_tt = py[n], pt[n], ptt[n]
    tot_ty, tot_yy = pty[n], pyy[n]
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 14.0:
            continue
        n1 = k
        st1, stt1, sy1, sty1, syy1 = pt[k], ptt[k], py[k], pty[k], pyy[k]
        n2 = n - k
        st2, stt2 = tot_t - st1, tot_tt - stt1
        sy2, sty2, syy2 = tot_y - sy1, tot_ty - sty1, tot_yy - syy1
        den1 = n1 * stt1 - st1 * st1
        b1 = (n1 * sty1 - st1 * sy1) / den1 if den1 > 1e-12 else 0.0
        a1 = (sy1 - b1 * st1) / n1
        e1 = syy1 - a1 * sy1 - b1 * sty1
        den2 = n2 * stt2 - st2 * st2
        b2 = (n2 * sty2 - st2 * sy2) / den2 if den2 > 1e-12 else 0.0
        a2 = (sy2 - b2 * st2) / n2
        e2 = syy2 - a2 * sy2 - b2 * sty2
        tot = (e1 if e1 > 0.0 else 0.0) + (e2 if e2 > 0.0 else 0.0)
        if best is None or tot < best[1]:
            best = (k, tot, a1, b1, a2, b2)
    return best


def noise_sigma(yc):
    """Within-level noise from residuals to a 3-point rolling median."""
    res = []
    n = len(yc)
    for i in range(n):
        w = yc[max(0, i - 1):min(n, i + 2)]
        res.append(abs(yc[i] - med(w)))
    return max(0.05, 1.4826 * med(res))


def rolling_med(y, half):
    n = len(y)
    return [med(y[max(0, i - half):min(n, i + half + 1)]) for i in range(n)]


def qtrack(y, half=10):
    """Upper-level track: rolling 75th percentile (averages out the
    operating-level mix)."""
    n = len(y)
    out = []
    for i in range(n):
        w = sorted(y[max(0, i - half):min(n, i + half + 1)])
        out.append(w[min(len(w) - 1, int(0.75 * len(w)))])
    return out


def rise_onset(tc, yc, k, base):
    """Transition-zone departure on a 7-point rolling median.
    Extrapolates the smoothed level's crossing of base+d1 / base+d2 back
    to the baseline; if the zone spans a data gap, the onset is the gap
    midpoint instead (the level rose inside the gap)."""
    sig = noise_sigma(yc)
    d1 = max(0.05, 0.5 * sig)
    d2 = max(0.25, 3.0 * sig)
    sm = rolling_med(yc, 3)
    n = len(yc)
    start = max(0, k - 15)
    hi = None
    for i in range(start, n):
        if sm[i] >= base + d2 and (i + 2 >= n or sm[i + 1] >= base + d1):
            hi = i
            break
    if hi is None:
        return None
    lo = None
    for i in range(hi - 1, -1, -1):
        if sm[i] <= base + d1:
            lo = i
            break
    if lo is None:
        return tc[hi]
    t_lo, t_hi = tc[lo], tc[hi]
    gi, gsz = None, 0.0
    for i in range(lo + 1, hi + 1):
        if tc[i] - tc[i - 1] > gsz:
            gi, gsz = i, tc[i] - tc[i - 1]
    if gsz > 5.0:
        return 0.5 * (tc[gi - 1] + tc[gi])
    if t_hi <= t_lo:
        return t_lo
    est = t_lo - d1 * (t_hi - t_lo) / (d2 - d1)
    return min(max(est, t_lo - 2.0), t_hi)


def local_const_split(tc, yc, center, half=12.0):
    """Sharp-edge split on raw readings within +-half days of center.
    Returns the split midpoint time, or None."""
    idx = [i for i in range(len(tc)) if abs(tc[i] - center) <= half]
    if len(idx) < 8:
        return None
    tt = [tc[i] for i in idx]
    yy = [yc[i] for i in idx]
    p = prefix(tt, yy)
    best = None
    for k in range(3, len(tt) - 2):
        s1 = seg(p, 0, k)
        s2 = seg(p, k, len(tt))
        e1 = s1[5] - s1[3] * s1[3] / s1[0]
        e2 = s2[5] - s2[3] * s2[3] / s2[0]
        tot = max(e1, 0.0) + max(e2, 0.0)
        if best is None or tot < best[1]:
            best = (k, tot)
    if best is None:
        return None
    k = best[0]
    return 0.5 * (tt[k - 1] + tt[k])


def spike_bump(tc, yc):
    """Direct bump detector: a peak in the rolling median that recovers.
    Returns the bump onset time, or None."""
    n = len(tc)
    if n < 20:
        return None
    rm = rolling_med(yc, 2)
    base = pct(rm, 0.25)
    # upper operating level from the 60th percentile (the 75th is already
    # contaminated by the bump itself when the bump is a large share)
    base_hi = pct(rm, 0.6)
    pk = max(rm)             # a mere switch to the high level must not count
    i_pk = rm.index(pk)
    if pk - base < SPIKE_MIN or pk - base_hi < 0.15:
        return None
    if i_pk > n - n // 7 - 3:
        return None  # no recovery data after the peak
    end_level = med(rm[-max(3, n // 5):])
    if end_level - base > 0.35:
        return None
    if (pk - end_level) / (pk - base) < 0.5:
        return None
    # elevation run around the peak: readings above the midpoint level
    thr_e = base + 0.5 * (pk - base)
    run = []
    for i in range(n):
        if yc[i] > thr_e:
            run.append(i)
    # the run containing the peak, allowing one sub-threshold gap
    lo_i = i_pk
    while lo_i > 0 and (yc[lo_i - 1] > thr_e or
                        (lo_i > 1 and yc[lo_i - 2] > thr_e)):
        lo_i -= 1
    hi_i = i_pk
    while hi_i < n - 1 and (yc[hi_i + 1] > thr_e or
                            (hi_i < n - 2 and yc[hi_i + 2] > thr_e)):
        hi_i += 1
    if hi_i - lo_i + 1 < 4 or tc[hi_i] - tc[lo_i] < 2.0:
        return None
    # onset: where the rolling median first crossed the midpoint level
    j = i_pk
    while j > 0 and rm[j - 1] > thr_e:
        j -= 1
    onset = 0.5 * (tc[j - 1] + tc[j]) if j > 0 else tc[j]
    # a confirmed change needs >=6 readings before onset spanning >=10d
    pre = [i for i in range(n) if tc[i] < onset]
    if len(pre) < 6 or (pre and tc[pre[-1]] - tc[pre[0]] < 10.0):
        return None
    return onset


def classify(t, v):
    y = [math.log(x) for x in v]
    act = peel_floor(t, y)
    ta = [t[i] for i in act]
    ya = [y[i] for i in act]
    # Rule A / B use the full active set (glitches count, floor excluded).
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    keep = drop_glitches(ta, ya)
    tc = [ta[i] for i in keep]
    yc = [ya[i] for i in keep]
    if len(tc) < 15 or tc[-1] - tc[0] < 14.0:
        return "insufficient_data", None

    bump = spike_bump(tc, yc)
    if bump is not None:
        edge = local_const_split(tc, yc, bump)
        return "spike_recovery", edge if edge is not None else bump

    split = best_split(tc, yc)
    if split is None:
        return tail_check(tc, yc)
    k, _sse, a1, b1, a2, b2 = split
    tk = 0.5 * (tc[k - 1] + tc[k])
    lpre = med(yc[:k])
    base = pct(yc[:k], 0.75)  # upper operating level before the change
    post = yc[k:]
    lmid = lpre
    for i in range(len(post)):
        m = med(post[max(0, i - 2):i + 3])
        if m > lmid:
            lmid = m
    lend = med(post[-max(3, len(post) // 3):])
    jump = (a2 + b2 * tk) - (a1 + b1 * tk)
    change = max(abs(jump), abs(lend - lpre), abs(lmid - lpre))
    if change < STEP_MIN:
        return tail_check(tc, yc)

    # sustained rise: post segment keeps climbing after onset.
    # The raw post slope is fooled by operating-level mix shifts, so test
    # the rise on the upper-level track as well.
    q = qtrack(yc)
    qs = best_split(tc, q)
    rise = False
    qtk = None
    if qs is not None:
        qk, _sq, _a1q, _b1q, _a2q, b2q = qs
        qtk = 0.5 * (tc[qk - 1] + tc[qk])
        post_q = q[qk:]
        # still rising at the end? compare time-thirds of the post segment
        # (index thirds break when readings cluster in time)
        t0, t1 = tc[qk], tc[-1]
        mid_q = [post_q[i] for i in range(len(post_q))
                 if t0 + (t1 - t0) / 3 <= tc[qk + i] < t0 + 2 * (t1 - t0) / 3]
        end_q = [post_q[i] for i in range(len(post_q))
                 if tc[qk + i] >= t0 + 2 * (t1 - t0) / 3]
        end_q = med(end_q) if end_q else med(post_q[-3:])
        mid_q = med(mid_q) if mid_q else med(post_q)
        if (b2q * (tc[-1] - tc[qk]) >= RISE_MIN and lend - lpre >= RISE_MIN
                and end_q - mid_q >= 0.06):
            rise = True
    if rise:
        est = rise_onset(tc, yc, k, base)
        cands = [c for c in (qtk, est) if c is not None]
        return "sustained_rise", sum(cands) / len(cands) if cands else tk
    # step: jump to a persistent higher plateau
    edge = local_const_split(tc, yc, tk)
    onset = edge if edge is not None else tk
    if jump >= STEP_MIN and lend - lpre >= STEP_MIN:
        return "step_stable", onset
    if lend - lpre >= STEP_MIN and abs((a2 + b2 * tc[-1]) - (a2 + b2 * tk)) < 0.12:
        return "step_stable", onset
    return tail_check(tc, yc)


def tail_check(tc, yc):
    """Rule C: clear upward departure only at the very end, 2-5 readings."""
    base = med(yc[:-8]) if len(yc) > 12 else med(yc[: max(1, len(yc) // 2)])
    j = len(yc)
    while j > 0 and yc[j - 1] > base + 0.15:
        j -= 1
    cnt = len(yc) - j
    if 2 <= cnt <= 5 and med(yc[j:]) - base >= 0.2:
        if yc[-1] > base + 0.15:
            mid = 0.5 * (tc[j - 1] + tc[j]) if j > 0 else tc[j]
            if tc[-1] - mid < 7.0:
                early = max(med(yc[i:i + 5]) for i in range(0, max(1, j - 4)))
                if med(yc[j:]) > early + 0.1:
                    return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
