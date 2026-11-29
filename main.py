#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one UTF-8 JSON line {"timestamps": [...], "values": [...]} from each
.in file in MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the same-stem .out file in
MAKEFUN_OUTPUT_DIR (default /output). Standard library only.

Method, in brief: drop low inactive floor readings (long runs of them are
inactive periods; isolated ones count as glitches), flag isolated sensor
glitches, then work in log space on the remaining active readings. A
smoothed series exposes spike / transient segments; a prefix-sum
changepoint scan separates a persistent step from a sustained rise;
house confirmation counts and the end-of-series rule decide the rest.
"""

import bisect
import json
import math
import os
from statistics import median

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------

def _med_small(xs):
    """Median of a short list, without statistics.median's overhead."""
    ys = sorted(xs)
    c = len(ys)
    mid = c // 2
    if c % 2:
        return ys[mid]
    return 0.5 * (ys[mid - 1] + ys[mid])


def detect_floor(vs):
    """Flag readings belonging to a low inactive floor cluster.

    The floor is a cluster of values far below the active level. It may
    drift slightly, so one large internal ratio gap is allowed and the
    cluster is whatever sits below that gap; the search is repeated once
    against the refined active level.
    """
    n = len(vs)
    floor = [False] * n
    med = median(vs)
    for _ in range(2):
        cand = sorted(x for x in vs if x < 0.38 * med)
        if len(cand) < 2:
            break
        gi, gr = -1, 1.0
        for i in range(len(cand) - 1):
            if cand[i] > 0:
                r = cand[i + 1] / cand[i]
                if r > gr:
                    gr, gi = r, i
        if gr >= 2.0:
            low = cand[:gi + 1]
        elif cand[-1] <= 6.5 * cand[0]:
            low = cand
        else:
            break
        rest = [x for x in vs if x > low[-1]]
        if not rest or len(low) > 0.6 * n:
            break
        if low[-1] >= 0.5 * median(rest):
            break
        newfloor = [x <= low[-1] for x in vs]
        # Accept the split only if the floor is genuinely separate from
        # the active readings: either a clear value gap above it, or its
        # readings are isolated singles/pairs (a recurring idle level).
        # A smooth rise starting low fails both tests, as it should.
        run = 0
        maxrun = 0
        for f in newfloor:
            run = run + 1 if f else 0
            if run > maxrun:
                maxrun = run
        separated = min(rest) > 2.2 * low[-1]
        isolated = maxrun <= 3
        # A tight low cluster that stays a minority and sits clearly
        # below every active reading is a recurring idle level, even
        # when its readings come in short runs - but only if it is
        # interleaved with the active readings. A pure low prefix is a
        # rise starting low, not an idle level.
        first_floor = newfloor.index(True)
        last_floor = n - 1 - newfloor[::-1].index(True)
        first_rest = newfloor.index(False)
        last_rest = n - 1 - newfloor[::-1].index(False)
        interleaved = first_rest < last_floor and first_floor < last_rest
        recurring = (
            low[-1] <= 2.0 * low[0]
            and len(low) <= 0.45 * n
            and min(rest) > 1.35 * low[-1]
            and interleaved
        )
        if not (separated or isolated or recurring):
            break
        if newfloor == floor:
            break
        floor = newfloor
        med = median(rest)
    return floor


def inactive_mask(floor):
    """Runs of at least 3 floor readings are inactive periods."""
    n = len(floor)
    inact = [False] * n
    i = 0
    while i < n:
        if floor[i]:
            j = i
            while j < n and floor[j]:
                j += 1
            if j - i >= 3:
                for k in range(i, j):
                    inact[k] = True
            i = j
        else:
            i += 1
    return inact


def detect_glitches(w, s):
    """Flag isolated readings by their residual from the smoothed series.

    A glitch's residual is large while the residuals around it stay
    small; a genuine step or spike moves the smoothed series with the
    readings, so its points keep small residuals and are never flagged.
    """
    m = len(w)
    gl = [False] * m
    if m < 4:
        return gl
    big = math.log(2.2)
    small = math.log(1.4)
    r = [w[i] - s[i] for i in range(m)]
    for i in range(m):
        if abs(r[i]) <= big:
            continue
        lo = max(0, i - 3)
        hi = min(m, i + 4)
        neigh = [abs(r[j]) for j in range(lo, hi) if j != i]
        if len(neigh) >= 3 and _med_small(neigh) <= small:
            gl[i] = True
    return gl


def smooth(w, half=2):
    """Running median, the robust smoother used for segment detection."""
    m = len(w)
    out = [0.0] * m
    for i in range(m):
        lo = max(0, i - half)
        hi = min(m, i + half + 1)
        out[i] = _med_small(w[lo:hi])
    return out


# --------------------------------------------------------------------------
# changepoint scan (least squares in log space, O(n) via prefix sums)
# --------------------------------------------------------------------------

class Scan:
    def __init__(self, t, w):
        m = len(w)
        self.m = m
        sw = [0.0] * (m + 1)
        sww = [0.0] * (m + 1)
        su = [0.0] * (m + 1)
        suu = [0.0] * (m + 1)
        suw = [0.0] * (m + 1)
        t0 = t[0]
        for i in range(m):
            u = t[i] - t0
            x = w[i]
            sw[i + 1] = sw[i] + x
            sww[i + 1] = sww[i] + x * x
            su[i + 1] = su[i] + u
            suu[i + 1] = suu[i] + u * u
            suw[i + 1] = suw[i] + u * x
        self.sw, self.sww, self.su, self.suu, self.suw = sw, sww, su, suu, suw

    def const_sse(self, a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        s = self.sw[b] - self.sw[a]
        return (self.sww[b] - self.sww[a]) - s * s / cnt

    def lin_fit(self, a, b):
        """(sse, intercept, slope) of the least squares line on [a, b)."""
        cnt = b - a
        if cnt < 2:
            return self.const_sse(a, b), 0.0, 0.0
        su = self.su[b] - self.su[a]
        suu = self.suu[b] - self.suu[a]
        sw = self.sw[b] - self.sw[a]
        sww = self.sww[b] - self.sww[a]
        suw = self.suw[b] - self.suw[a]
        den = cnt * suu - su * su
        if den <= 1e-12:
            return max(sww - sw * sw / cnt, 0.0), sw / cnt, 0.0
        slope = (cnt * suw - su * sw) / den
        inter = (sw - slope * su) / cnt
        return max(sww - inter * sw - slope * suw, 0.0), inter, slope


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

def _confirm(ats, onset_t):
    """House confirmation counts around an estimated onset time."""
    pc = bisect.bisect_left(ats, onset_t)
    pre_ok = pc >= 6 and pc >= 2 and (ats[pc - 1] - ats[0]) >= 10.0
    post_n = len(ats) - pc
    post_ok = post_n >= 7 and post_n >= 2 and (ats[-1] - ats[pc]) >= 14.0
    return pre_ok, post_ok, pc


def _cross_onset(ct, s, k, cross):
    """Time the smoothed log series crosses `cross` at boundary k."""
    if k <= 0:
        return ct[0]
    if k >= len(ct):
        return ct[-1]
    a, b = s[k - 1], s[k]
    if b > a:
        frac = (cross - a) / (b - a)
    else:
        frac = 0.5
    frac = min(1.0, max(0.0, frac))
    return ct[k - 1] + frac * (ct[k] - ct[k - 1])


def _rise_onset(ct, w, s, k, pre_med, ssc):
    """Onset of a sustained rise.

    The raw changepoint of a constant+linear fit can sit well before the
    real departure when the baseline itself shifted a little earlier,
    and a fixed fraction-of-gain crossing is reached late on a rise that
    is linear in value (concave in log space). So: fit a line to the
    smoothed log series over the lower-middle band of the rise (20% to
    55% of the total gain) and extrapolate it back to just above the
    pre-rise baseline. Falls back to a sustained 13%-of-gain crossing.
    """
    tail = w[max(0, len(w) - max(3, len(w) // 10)):]
    total = median(tail) - pre_med
    if total <= 0:
        return 0.5 * (ct[k - 1] + ct[k]) if k > 0 else ct[0]
    lo = pre_med + 0.20 * total
    hi = pre_med + 0.55 * total
    j = k
    while j < len(ct) and s[j] < lo:
        j += 1
    band = []
    while j < len(ct) and s[j] <= hi + 0.05 * total:
        band.append(j)
        j += 1
    if len(band) >= 3:
        t0 = ct[band[0]]
        n = len(band)
        st = sum(ct[i] - t0 for i in band)
        ss = sum(s[i] for i in band)
        stt = sum((ct[i] - t0) ** 2 for i in band)
        sts = sum((ct[i] - t0) * s[i] for i in band)
        den = n * stt - st * st
        if den > 1e-12:
            slope = (n * sts - st * ss) / den
            inter = (ss - slope * st) / n
            if slope > 1e-9:
                target = pre_med + 0.07 * total
                t_on = t0 + (target - inter) / slope
                if ct[0] <= t_on <= ct[band[0]]:
                    return t_on
    level = pre_med + max(2.0 * ssc, 0.13 * total)
    j = k
    while j < len(ct):
        if s[j] >= level and median(s[j:j + 3]) >= level:
            break
        j += 1
    if j >= len(ct):
        return 0.5 * (ct[k - 1] + ct[k]) if k > 0 else ct[0]
    return _cross_onset(ct, s, j, level)


def classify(ts, vs):
    pairs = sorted(
        (float(t), float(v)) for t, v in zip(ts, vs)
        if math.isfinite(t) and math.isfinite(v) and v > 0
    )
    if not pairs:
        return "insufficient_data", None
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    n = len(ts)

    floor = detect_floor(vs)
    inact = inactive_mask(floor)
    active = [i for i in range(n) if not inact[i]]
    if len(active) < 15:  # rule A
        return "insufficient_data", None
    ats = [ts[i] for i in active]
    if ats[-1] - ats[0] < 14.0:  # rule B
        return "insufficient_data", None

    ana = [i for i in active if not floor[i]]
    if len(ana) < 8:
        return "no_change", None
    at = [ts[i] for i in ana]
    av = [vs[i] for i in ana]
    w_all = [math.log(x) for x in av]
    s_all = smooth(w_all)
    gl = detect_glitches(w_all, s_all)
    keep0 = [i for i in range(len(ana)) if not gl[i]]
    ct = [at[i] for i in keep0]
    w = [w_all[i] for i in keep0]
    s = [s_all[i] for i in keep0]
    if len(ct) < 8:
        return "no_change", None

    m = len(ct)
    resid = [w[i] - s[i] for i in range(m)]
    sig = max(1.4826 * median([abs(r) for r in resid]), 0.01)
    diffs = [abs(s[i + 1] - s[i]) for i in range(m - 1)]
    ssc = max(1.4826 * median(diffs) / math.sqrt(2.0), 0.008)
    h = max(0.15, 4.0 * ssc)  # elevation threshold on the smoothed series

    # Reference level from the two ends (both are baseline for a spike).
    q = max(4, m // 4)
    ref = median(w[:q] + w[-q:])

    # ---- elevated segments: spikes and restart transients ----------------
    # Elevation and recovery are judged against the local level just
    # before the segment, not a global reference: a spike on a shifted
    # plateau is still a spike, and a cycle peak on a plateau is not.
    excluded = [False] * m
    i = 0
    while i < m:
        if s[i] > ref + h:
            j = i
            while j < m and s[j] > ref + h:
                j += 1
            if j < m:
                seg_med = median(w[i:j])
                lref = median(w[max(0, i - 20):i]) if i >= 4 else ref
                elev = seg_med - lref
                if elev >= max(h, 2.2 * sig):
                    after_med = median(w[j:j + 400])
                    remain = after_med - lref
                    recovered = remain <= max(2.5 * sig, 0.10, 0.50 * elev)
                    if recovered:
                        # Up and back to the local baseline: a temporary
                        # effect. Return it as a spike only if it has the
                        # size, span and confirmation a real spike needs;
                        # otherwise just keep its readings out of the scan.
                        peak_at_start = s[i] >= max(s[i:j]) - 1e-9
                        decays = s[j - 1] < s[i] - 0.4 * (s[i] - lref)
                        after_gap = i > 0 and (ct[i] - ct[i - 1]) > 3.0
                        transient = (
                            (i <= 2 or after_gap) and peak_at_start and decays
                            and (j - i) <= 8
                        )
                        span_ok = (ct[j - 1] - ct[i]) >= 3.0 or (j - i) >= 5
                        onset = _cross_onset(
                            ct, s, i, lref + 0.5 * (seg_med - lref))
                        pre_ok, post_ok, _ = _confirm(ats, onset)
                        if (not transient and span_ok and (j - i) >= 3
                                and pre_ok and post_ok):
                            return "spike_recovery", onset
                        for k in range(i, j):
                            excluded[k] = True
            i = j
        else:
            i += 1

    # ---- changepoint scan for a persistent step or a sustained rise ------
    keep = [k for k in range(m) if not excluded[k]]
    if len(keep) < 8:
        return "no_change", None
    ct2 = [ct[k] for k in keep]
    w2 = [w[k] for k in keep]
    s2 = [s[k] for k in keep]
    m2 = len(ct2)
    scan = Scan(ct2, w2)
    sw, sww = scan.sw, scan.sww
    su, suu, suw = scan.su, scan.suu, scan.suw
    tot_w, tot_ww = sw[m2], sww[m2]
    best_step = (float("inf"), -1)
    best_rise = (float("inf"), -1)
    for k in range(3, m2 - 2):
        left = sww[k] - sw[k] * sw[k] / k
        rw = tot_w - sw[k]
        right = (tot_ww - sww[k]) - rw * rw / (m2 - k)
        c = left + right
        if c < best_step[0]:
            best_step = (c, k)
        if k < m2 - 3:
            cnt = m2 - k
            su_k = su[m2] - su[k]
            suu_k = suu[m2] - suu[k]
            suw_k = suw[m2] - suw[k]
            den = cnt * suu_k - su_k * su_k
            if den > 1e-12:
                slope = (cnt * suw_k - su_k * rw) / den
                inter = (rw - slope * su_k) / cnt
                c = left + max((tot_ww - sww[k]) - inter * rw - slope * suw_k,
                               0.0)
            else:
                c = left + right
            if c < best_rise[0]:
                best_rise = (c, k)

    cand = None  # (label, onset, pre_ok, post_ok)
    if best_step[1] > 0 and best_rise[1] > 0:
        ks = best_step[1]
        shift = median(w2[ks:]) - median(w2[:ks])
        kr = best_rise[1]
        _, inter_r, slope_r = scan.lin_fit(kr, m2)
        rise_gain = slope_r * (ct2[-1] - ct2[kr])
        end_gain = inter_r + slope_r * (ct2[-1] - ct2[0]) - median(w2[:kr])
        step_ok = shift >= max(3.2 * sig, 0.11)
        rise_ok = (
            slope_r > 0
            and rise_gain >= max(3.2 * sig, 0.11)
            and end_gain >= max(2.8 * sig, 0.10)
        )
        if step_ok or rise_ok:
            # Shape: a step's post segment is flat once it arrives, a
            # rise's post segment keeps trending. Judge the trend of the
            # post segment at the step changepoint (the rise model's own
            # changepoint is biased, since a line nests a constant and
            # its SSE wins by construction).
            label = None
            onset = None
            if step_ok:
                _, _, slope_s = scan.lin_fit(ks, m2)
                post_gain = slope_s * (ct2[-1] - ct2[ks])
                if post_gain >= max(2.5 * sig, 0.25 * shift):
                    kk = kr if rise_ok else ks
                    label = "sustained_rise"
                    onset = _rise_onset(ct2, w2, s2, kk,
                                        median(w2[:kk]), ssc)
                else:
                    pre_med = median(w2[:ks])
                    post = w2[ks:]
                    post_med = median(post)
                    # persistence: the last third must stay up
                    tail3 = post[max(0, len(post) - max(3, len(post) // 3)):]
                    if median(tail3) - pre_med >= max(3.0 * sig, 0.10):
                        label = "step_stable"
                        onset = _cross_onset(
                            ct2, s2, ks, pre_med + 0.5 * (post_med - pre_med))
            else:
                label = "sustained_rise"
                onset = _rise_onset(ct2, w2, s2, kr, median(w2[:kr]), ssc)
            if label is not None:
                pre_ok, post_ok, _ = _confirm(ats, onset)
                if pre_ok and post_ok:
                    return label, onset
                cand = (label, onset, pre_ok, post_ok)

    # ---- rule C and other unconfirmed end-of-series departures -----------
    # Elevated suffix of the smoothed series.
    j = m
    while j > 0 and s[j - 1] > ref + h:
        j -= 1
    tail_n = m - j
    if tail_n >= 2:
        tail_med = median(w[j:])
        just_before = median(w[max(0, j - 5):j]) if j >= 1 else None
        # "Return to an earlier high regime": a good share of the
        # earlier readings already sat at the tail's level (an
        # oscillating series does; a fresh departure does not).
        returns = False
        if j >= 3 and just_before is not None:
            tol_lvl = max(2.5 * sig, 0.09)
            near = sum(1 for x in w[:j] if abs(x - tail_med) <= tol_lvl)
            returns = (
                near >= 0.15 * j
                and just_before < tail_med - 0.5 * h
            )
        peak_at_start = s[j] >= max(s[j:]) - 1e-9
        decays = s[-1] < s[j] - 0.4 * (s[j] - ref)
        transient_tail = peak_at_start and decays and tail_n <= 8
        if not returns and not transient_tail and tail_med - ref >= h:
            if cand is not None and not cand[3]:
                return "insufficient_data", None
            if tail_n <= 5:
                idx = bisect.bisect_left(ats, ct[j])
                if 0 < idx < len(ats):
                    mid = 0.5 * (ats[idx - 1] + ct[j])
                    if ats[-1] - mid < 7.0:
                        return "insufficient_data", None
            elif tail_n == 6:
                return "insufficient_data", None

    return "no_change", None


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def solve_file(path_in, path_out):
    label, onset = "no_change", None
    try:
        with open(path_in, "r", encoding="utf-8") as f:
            data = json.loads(f.readline())
        label, onset = classify(data["timestamps"], data["values"])
    except Exception:
        label, onset = "no_change", None
    if label in CHANGE_LABELS:
        if onset is None or not math.isfinite(onset):
            label, onset = "no_change", None
    else:
        onset = None
    with open(path_out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    try:
        names = sorted(os.listdir(indir))
    except OSError:
        return
    for name in names:
        if name.endswith(".in"):
            solve_file(
                os.path.join(indir, name),
                os.path.join(outdir, name[:-3] + ".out"),
            )


if __name__ == "__main__":
    main()
