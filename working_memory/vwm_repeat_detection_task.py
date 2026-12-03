#!/usr/bin/env python3
# Visual working memory repeat-detection task (2-back).
# Letters and digits appear one at a time at the centre of the screen, each
# followed by a blank ISI drawn from a truncated normal distribution.
# Participants press SPACE when a symbol matches the one two before it.
# A short practice block (repeated once if performance is low) precedes the
# test block. The practice length, mean ISI, test block length and target rate
# are set in the start-up dialog (defaults: 45 s, 2 s, 15 min, 25% of symbols). Data are saved to
# data/<subject>/ as two files, with every run added to the same two:
# <prefix>_s<N>_trials.csv (one row per symbol shown) and <prefix>_s<N>_summary.csv
# (one row per block, with the settings, seed and scores). Each run uses a new
# random sequence; the seed in the summary rebuilds it. Change TASK_VERSION
# whenever you edit this script, so the data say which version produced them.

import traceback
import sys
import bisect

try:
    from psychopy import visual, core, event, gui, monitors
    from psychopy.hardware import keyboard
    import numpy as np
    import csv
    import os
    import json
    import uuid
    import platform
    from datetime import datetime

    # ---- Parameters ----
    P = dict(
        # Timing (seconds). Each symbol is shown for symbol_dur, then a blank
        # ISI drawn from N(isi_mean, isi_sd); draws outside the ISI limits are
        # redrawn. isi_sd=0 gives a fixed ISI.
        symbol_dur=0.25,
        symbol_round_to_frames=True,  # snap symbol_dur to whole frames at the measured refresh rate
        isi_mean=2.0,
        isi_sd=0.3,
        isi_trunc_sd=1.0,       # ISI limits = isi_mean +/- isi_trunc_sd * isi_sd (follows the mean automatically)
        isi_min=None,           # only used if isi_trunc_sd is None: fixed limits in seconds
        isi_max=None,
        isi_round_to_frames=True,     # snap each ISI to whole frames
        stream_duration=900.0,
        practice_duration=45.0,
        run_practice=True,
        practice_max_runs=2,
        practice_pass_hit_rate=0.5,

        # Response
        response_key="space",
        response_window=1.5,
        late_response_window=1.0,     # presses this long after the hit window count as late, not FA

        # Sequence
        target_lag=2,                 # n in n-back
        target_rate_mode="per_presentation",  # or "per_minute"
        target_pct=25.0,              # per_presentation mode: % of symbols that are targets
        targets_per_min=15.0,         # per_minute mode: targets per minute
        # practice_duration, isi_mean, stream_duration and the target rate above are defaults:
        # they can be changed in the start-up dialog for each participant.
        min_repeat_gap=10,
        min_target_gap=1,             # min distance between targets, in symbols; 1 = back-to-back targets allowed
        first_event_min_s=6.0,
        symbols="ACDEFHJKMNPRTUVWXY3479",  # visually confusable characters excluded

        # Display (pixels, RGB 0-255)
        symbol_height=200,
        symbol_font="Arial",
        symbol_col=(0, 0, 0),
        bkgd_col=(160, 160, 160),
        show_placeholder=True,
        placeholder_radius=5,
        placeholder_col=(90, 90, 90),
        use_mask=False,
        mask_radius=84,
        mask_col=(140, 140, 140),

        frmrate_expected=60,
        practice_seed_offset=100000,
    )

    # ---- macOS pyglet fix ----
    # pyglet 1.5 on macOS can reuse a stale event wrapper and crash mid-run
    # ("ObjCInstance ... has no attribute b'type'"); this clears stale wrappers.
    def patch_pyglet_macos():
        if sys.platform != "darwin":
            return False
        try:
            from ctypes import c_void_p
            from pyglet.libs.darwin.cocoapy import runtime
            original_new = runtime.ObjCInstance.__new__

            def checked_new(cls, object_ptr):
                if not isinstance(object_ptr, c_void_p):
                    object_ptr = c_void_p(object_ptr)
                cached = cls._cached_objects.get(object_ptr.value)
                if (cached is not None and runtime.objc.object_getClass(object_ptr)
                        != cached.objc_class.ptr.value):
                    del cls._cached_objects[object_ptr.value]
                return original_new(cls, object_ptr)

            runtime.ObjCInstance.__new__ = staticmethod(checked_new)
            return True
        except Exception as e:
            print(f"[could not apply the macOS pyglet fix: {e}]")
            return False

    PYGLET_MAC_FIX = patch_pyglet_macos()


    def is_pyglet_mac_glitch(err):
        return isinstance(err, AttributeError) and "ObjCInstance" in str(err)

    # ---- Data files ----
    DATA_DIR = "data"
    FILE_PREFIX = "VWMcentre"
    TASK_VERSION = "psychopy-2026-12-03"   # change this whenever you edit the task

    # One row per symbol shown. trial counts from 1 within each block; onset_s
    # is from the start of the block. response = pressed during this symbol's
    # response window (or, for a non-target, while it was the latest symbol);
    # rt_ms is the first such press. late_rt_ms: a target pressed too late.
    # n_presses: all response-key presses credited to this symbol.
    TRIAL_FIELDS = [
        "run_id", "subject", "phase", "trial", "onset_s", "symbol",
        "is_target", "response", "rt_ms", "outcome", "late_rt_ms", "n_presses",
    ]

    # One row per block. seed = the seed that generated this block's sequence.
    # Rates and d'/criterion use the log-linear correction (add 0.5 to each
    # count and 1 to each number of trials). end_reason: completed, escape,
    # left full screen (browser) or error. frame_rate / dropped_frames: timing check.
    SUMMARY_FIELDS = [
        "run_id", "subject", "phase", "started", "datetime", "task_version",
        "seed", "practice_length_s", "isi_mean_s", "planned_duration_s",
        "target_rate", "target_rate_unit",
        "n_trials", "n_targets", "n_nontargets",
        "n_hits", "n_misses", "n_late", "n_false_alarms", "n_correct_rejections",
        "hit_rate", "fa_rate", "dprime", "criterion",
        "mean_rt_ms", "median_rt_ms", "completed", "end_reason",
        "symbol_height_px", "viewing_distance_cm", "frame_rate", "dropped_frames",
    ]


    # ---- Helpers ----
    class AbortExperiment(Exception):
        pass


    def rgb255_to_psychopy(rgb):
        return [(c / 127.5) - 1 for c in rgb]


    def signal_detection(n_hits, n_targets, n_fa, n_nontargets):
        """d' and criterion c with the log-linear correction."""
        from statistics import NormalDist
        if not n_targets or not n_nontargets:
            return "", ""
        z = NormalDist().inv_cdf
        zh = z((n_hits + 0.5) / (n_targets + 1))
        zf = z((n_fa + 0.5) / (n_nontargets + 1))
        return zh - zf, -(zh + zf) / 2


    def soa_of(p):
        return p["symbol_dur"] + p["isi_mean"]


    def min_soa(p):
        return p["symbol_dur"] + p["isi_min"]


    def max_soa(p):
        return p["symbol_dur"] + p["isi_max"]


    def retention_interval(p):
        return int(p["target_lag"]) * soa_of(p)


    def no_repeat_window(p):
        return max(int(p["min_repeat_gap"]), int(p["target_lag"]))


    def min_gap_presentations(p):
        return max(1, int(p["min_target_gap"]))


    # ---- Timing and parameter checks ----
    def frame_dur(p):
        return 1.0 / float(p.get("frmrate_measured") or p["frmrate_expected"])


    def resolve_timing(p):
        """Work out the ISI limits and the frame-snapped symbol duration from
        the parameters. Called at startup and again once the refresh rate has
        been measured. The requested symbol duration is kept separately."""
        if p.get("isi_trunc_sd") is not None:
            k = float(p["isi_trunc_sd"])
            p["isi_min"] = float(p["isi_mean"]) - k * float(p["isi_sd"])
            p["isi_max"] = float(p["isi_mean"]) + k * float(p["isi_sd"])
        req = p.setdefault("symbol_dur_requested", p["symbol_dur"])
        if p.get("symbol_round_to_frames", False) and req > 0:
            fd = frame_dur(p)
            p["symbol_dur"] = max(1, int(round(req / fd))) * fd
        else:
            p["symbol_dur"] = req


    def check_params(p):
        problems = []
        if p["symbol_dur"] <= 0:
            problems.append("symbol_dur must be positive")
        if p["isi_sd"] < 0:
            problems.append("isi_sd cannot be negative")
        if p.get("isi_trunc_sd") is not None and p["isi_trunc_sd"] < 0:
            problems.append("isi_trunc_sd cannot be negative")
        if p["isi_min"] is None or p["isi_max"] is None:
            problems.append("set isi_trunc_sd, or set both isi_min and isi_max")
        elif not (0 < p["isi_min"] <= p["isi_mean"] <= p["isi_max"]):
            problems.append(
                f"ISI limits {p['isi_min']:.3f}-{p['isi_max']:.3f}s must satisfy "
                f"0 < isi_min <= isi_mean <= isi_max (with isi_trunc_sd, the "
                f"lower limit is isi_mean - isi_trunc_sd * isi_sd, so it must "
                f"stay above zero)")
        if p["response_window"] <= 0:
            problems.append("response_window must be positive")
        if p["late_response_window"] < 0:
            problems.append("late_response_window cannot be negative")
        if int(p["target_lag"]) < 1:
            problems.append("target_lag must be 1 or more")
        n_sym = len(set(p["symbols"]))
        if no_repeat_window(p) >= n_sym:
            problems.append(
                f"each symbol must differ from the previous {no_repeat_window(p)}, "
                f"but the pool only has {n_sym} distinct symbols — lower "
                f"min_repeat_gap or add symbols")
        if p["stream_duration"] <= 0:
            problems.append("the main task length must be positive")
        if target_rate(p) <= 0:
            problems.append("the target rate must be positive")
        elif not problems:
            # Targets must be at least min_gap symbols apart, which caps how
            # many can fit in the stream.
            gap = min_gap_presentations(p)
            prop = target_proportion(p)
            if gap == 1 and prop >= 1.0:
                problems.append("the target rate must be below 100% of symbols")
            elif gap > 1 and prop > 1.0 / gap:
                if p["target_rate_mode"] == "per_presentation":
                    limit = f"at most {100.0 / gap:.1f}% of symbols"
                else:
                    limit = (f"at most {60.0 / soa_of(p) / gap:.1f} targets "
                             f"per minute")
                problems.append(
                    f"too many targets: targets must be at least {gap} "
                    f"symbols apart, so {limit} can be targets")
        return problems


    def target_rate(p):
        if p["target_rate_mode"] == "per_presentation":
            return float(p["target_pct"])
        return float(p["targets_per_min"])


    def target_rate_unit(p):
        if p["target_rate_mode"] == "per_presentation":
            return "% of symbols"
        return "per minute"


    def target_proportion(p):
        """Expected fraction of symbols that are targets."""
        if p["target_rate_mode"] == "per_presentation":
            return float(p["target_pct"]) / 100.0
        return float(p["targets_per_min"]) * soa_of(p) / 60.0


    def timing_summary(p):
        soa = soa_of(p)
        lag = int(p["target_lag"])
        w = p["response_window"]
        return dict(
            symbol_dur=p["symbol_dur"],
            isi_mean=p["isi_mean"],
            isi_sd=p["isi_sd"],
            isi_min=p["isi_min"],
            isi_max=p["isi_max"],
            soa_mean=soa,
            soa_min=min_soa(p),
            soa_max=max_soa(p),
            target_lag=lag,
            retention_interval_mean=retention_interval(p),
            retention_interval_min=lag * min_soa(p),
            retention_interval_max=lag * max_soa(p),
            min_repeat_gap=int(p["min_repeat_gap"]),
            symbols_per_min=60.0 / soa,
            response_window=w,
            late_response_window=p["late_response_window"],
            window_past_next_symbol=w - min_soa(p),
            min_target_spacing=min_gap_presentations(p) * min_soa(p),
            n_presentations_approx=int(p["stream_duration"] // soa),
        )


    def print_timing(p):
        s = timing_summary(p)
        print("\n--- timing ---")
        fd = frame_dur(p)
        req = p.get("symbol_dur_requested", p["symbol_dur"])
        print(f"  refresh {1.0 / fd:.2f} Hz ({fd * 1000:.2f} ms/frame); symbol "
              f"{p['symbol_dur'] * 1000:.1f} ms "
              f"(~{p['symbol_dur'] / fd:.2f} frames)")
        if abs(req - p["symbol_dur"]) > 1e-6:
            print(f"  NOTE: symbol_dur {req * 1000:.1f} ms is not a whole number "
                  f"of frames, so it was snapped to {p['symbol_dur'] * 1000:.1f} ms")
        print(f"  display {s['symbol_dur']:.3f}s, then a blank ISI drawn from "
              f"N({s['isi_mean']:.2f}, {s['isi_sd']:.2f})s, kept within "
              f"{s['isi_min']:.2f}-{s['isi_max']:.2f}s")
        print(f"  SOA {s['soa_min']:.2f}-{s['soa_max']:.2f}s, mean "
              f"{s['soa_mean']:.2f}s   ({s['symbols_per_min']:.0f} symbols/min, "
              f"about {s['n_presentations_approx']} in the run)")
        print(f"  target = repeat of the symbol {s['target_lag']} back; memory "
              f"interval {s['retention_interval_min']:.2f}-"
              f"{s['retention_interval_max']:.2f}s, mean "
              f"{s['retention_interval_mean']:.2f}s")
        prop = target_proportion(p)
        print(f"  targets: {100 * prop:.1f}% of symbols, about "
              f"{prop * 60.0 / s['soa_mean']:.1f} per minute and "
              f"{int(round(prop * s['n_presentations_approx']))} in the "
              f"{duration_text(p['stream_duration'])} main task")
        print(f"  no other symbol repeats within {no_repeat_window(p)} symbols")
        gap = min_gap_presentations(p)
        print(f"  response window {s['response_window']:.2f}s; targets are placed "
              f"at random" + (", and can come back to back" if gap == 1 else
                              f", at least {gap} symbols apart"))
        if s["late_response_window"] > 0:
            print(f"  presses {s['response_window']:.2f}-"
                  f"{s['response_window'] + s['late_response_window']:.2f}s "
                  f"after a target are logged as late responses")
        if s["window_past_next_symbol"] > 0:
            print(f"  NOTE: the window can run up to "
                  f"{s['window_past_next_symbol']:.2f}s past the next symbol's "
                  f"onset, so a late response can overlap the following symbol.")
        else:
            print("  the window closes before the next symbol appears")
        print("---------------\n")


    def rule_text(p):
        lag = int(p["target_lag"])
        if lag == 1:
            return "the same as the one just before it"
        if lag == 2:
            return "the same as the one TWO before it"
        return f"the same as the one {lag} before it"


    def duration_text(secs):
        if secs < 60:
            return f"{secs:g} seconds"
        mins = secs / 60
        return f"{mins:g} minute" + ("" if mins == 1 else "s")


    def data_path(subj, name):
        folder = os.path.join(DATA_DIR, str(subj))
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, f"{FILE_PREFIX}_{name}")


    # ---- Sequence construction ----
    def draw_isis(rng, n, p):
        mean, sd = float(p["isi_mean"]), float(p["isi_sd"])
        lo, hi = float(p["isi_min"]), float(p["isi_max"])
        if sd <= 0 or hi <= lo:
            isis = np.full(n, mean)
        else:
            isis = rng.normal(mean, sd, n)
            bad = (isis < lo) | (isis > hi)
            while bad.any():
                isis[bad] = rng.normal(mean, sd, int(bad.sum()))
                bad = (isis < lo) | (isis > hi)
        if p.get("isi_round_to_frames", False):   # so logged ISIs match what was shown
            fd = 1.0 / float(p.get("frmrate_measured") or p["frmrate_expected"])
            frames = np.round(isis / fd)
            f_lo, f_hi = np.ceil(lo / fd - 1e-6), np.floor(hi / fd + 1e-6)
            if f_lo <= f_hi:
                frames = np.clip(frames, f_lo, f_hi)
            isis = frames * fd
        return isis


    def build_sequence(rng, duration, p):
        sdur = p["symbol_dur"]
        lag = int(p["target_lag"])
        min_gap = min_gap_presentations(p)
        no_repeat = no_repeat_window(p)

        n_max = int(np.ceil(duration / min_soa(p))) + 1
        isis = draw_isis(rng, n_max, p)
        onsets = np.concatenate([[0.0], np.cumsum(sdur + isis)[:-1]])
        ends = onsets + sdur + isis
        n_pres = int(np.sum(ends <= duration + 1e-9))
        onsets, ends, isis = onsets[:n_pres], ends[:n_pres], isis[:n_pres]
        stream_end = float(ends[-1]) if n_pres else 0.0

        first_ok = max(lag, int(np.searchsorted(
            onsets, p["first_event_min_s"] - 1e-9, side="left")))
        last_ok = int(np.searchsorted(
            onsets,
            stream_end - (p["response_window"] + p["late_response_window"]) + 1e-9,
            side="right")) - 1

        if p["target_rate_mode"] == "per_presentation":
            n_targets = int(round(p["target_pct"] / 100.0 * n_pres))
        else:
            n_targets = int(round(p["targets_per_min"] * stream_end / 60.0))

        span = last_ok + 1 - first_ok
        n_requested = n_targets
        max_fit = (span + min_gap - 1) // min_gap if span > 0 else 0
        n_targets = max(0, min(n_targets, max_fit))
        if n_targets < n_requested:
            print(f"[only {n_targets} of the {n_requested} requested targets "
                  f"fit in this stream]")

        # Targets go at random positions between first_ok and last_ok, at least
        # min_gap apart. Every arrangement that meets the spacing is equally
        # likely, so targets are spread evenly over the whole run, the number is
        # exact, and (with min_gap = 1) back-to-back targets happen by chance.
        slots = set()
        if n_targets > 0:
            free = span - (n_targets - 1) * (min_gap - 1)
            picks = np.sort(rng.choice(free, size=n_targets, replace=False))
            slots = {int(first_ok + x + k * (min_gap - 1))
                     for k, x in enumerate(picks)}

        syms = list(dict.fromkeys(p["symbols"]))
        seq_sym = [None] * n_pres
        for i in range(n_pres):
            if i in slots:
                seq_sym[i] = seq_sym[i - lag]
            else:
                banned = set(seq_sym[max(0, i - no_repeat):i])
                choices = [s for s in syms if s not in banned]
                seq_sym[i] = choices[int(rng.integers(len(choices)))]

        last_seen = {}
        repeat_lag = [0] * n_pres
        for i, s in enumerate(seq_sym):
            if s in last_seen:
                repeat_lag[i] = i - last_seen[s]
            last_seen[s] = i

        stream = []
        for i in range(n_pres):
            nback = seq_sym[i - lag] if i >= lag else ""
            stream.append(dict(
                idx=i,
                onset=float(onsets[i]),
                end=float(ends[i]),
                isi_after=float(isis[i]),
                isi_before=float(isis[i - 1]) if i > 0 else None,
                retention=float(onsets[i] - onsets[i - lag]) if i >= lag else None,
                symbol=seq_sym[i],
                is_target=(i >= lag and seq_sym[i] == nback),
                nback_symbol=nback,
                repeat_lag=repeat_lag[i],
                responded=False,
                rt=None,
                late_rt=None,
            ))
        return stream


    def validate_sequence(stream, p):
        problems = []
        lag = int(p["target_lag"])
        min_gap = min_gap_presentations(p)
        no_repeat = no_repeat_window(p)

        targets = [s["idx"] for s in stream if s["is_target"]]
        for a, b in zip(targets, targets[1:]):
            if b - a < min_gap:
                problems.append(f"targets {a} and {b} are only {b - a} apart")
        if targets and stream[targets[0]]["onset"] < p["first_event_min_s"] - 1e-9:
            problems.append(f"first target at {stream[targets[0]]['onset']:.1f}s, "
                            f"before {p['first_event_min_s']}s")
        end = stream[-1]["end"] if stream else 0.0
        if targets and (stream[targets[-1]]["onset"] + p["response_window"]
                        + p["late_response_window"] > end + 1e-9):
            problems.append(f"last target at {stream[targets[-1]]['onset']:.1f}s "
                            f"cannot be fully answered before the stream ends "
                            f"at {end:.1f}s")

        for s in stream:
            if not (p["isi_min"] - 1e-6 <= s["isi_after"] <= p["isi_max"] + 1e-6):
                problems.append(f"presentation {s['idx']} has an ISI of "
                                f"{s['isi_after']:.3f}s, outside the limits")
            if s["is_target"]:
                if s["repeat_lag"] != lag:
                    problems.append(f"target {s['idx']} repeats at lag "
                                    f"{s['repeat_lag']}, not {lag}")
            elif 0 < s["repeat_lag"] <= no_repeat:
                problems.append(f"presentation {s['idx']} ({s['symbol']}) "
                                f"repeats after only {s['repeat_lag'] - 1} "
                                f"other symbols")
        return problems


    # ---- Setup ----
    def show_error_dialog(lines):
        err = gui.Dlg(title="Please check the settings")
        for line in lines:
            err.addText(line)
        err.show()


    def get_subject_info(p):
        """Show the start-up dialog. The practice length, mean ISI, main task
        length and target rate entered here replace the defaults in P. The dialog is shown again,
        with the entries kept, until the settings pass the parameter checks."""
        rate_key = (f"Targets (% of symbols)"
                    if p["target_rate_mode"] == "per_presentation"
                    else "Targets per minute")
        info = {
            "Subject Number": 1,
            "Run practice first": True,
            "Practice length (s)": float(p["practice_duration"]),
            "Mean ISI (s)": float(p["isi_mean"]),
            "Main task length (min)": float(p["stream_duration"]) / 60.0,
            rate_key: target_rate(p),
        }
        order = ["Subject Number", "Run practice first", "Practice length (s)",
                 "Mean ISI (s)",
                 "Main task length (min)", rate_key]
        tips = {
            "Practice length (s)": "Length of each practice block (it runs a "
                                   "second time if the hit rate is low)",
            "Mean ISI (s)": f"Blank gap between symbols (SD {p['isi_sd']:g}s)",
            "Main task length (min)": "Length of the test block, not counting practice",
            rate_key: "How often the current symbol matches the one "
                      f"{int(p['target_lag'])} back",
        }
        defaults = {k: p[k] for k in ("practice_duration", "isi_mean", "stream_duration",
                                      "target_pct", "targets_per_min")}
        while True:
            dlg = gui.DlgFromDict(info, title="VWM Repeat Detection Task (centre)",
                                  order=order, tip=tips)
            if not dlg.OK:
                core.quit()
            try:
                subj = int(info["Subject Number"])
                practice_s = float(info["Practice length (s)"])
                isi_mean = float(info["Mean ISI (s)"])
                length_min = float(info["Main task length (min)"])
                rate = float(info[rate_key])
            except (TypeError, ValueError):
                show_error_dialog(["Every field except the checkbox must be a number."])
                continue

            p.update(defaults)
            p["practice_duration"] = practice_s
            p["isi_mean"] = isi_mean
            p["stream_duration"] = length_min * 60.0
            if p["target_rate_mode"] == "per_presentation":
                p["target_pct"] = rate
            else:
                p["targets_per_min"] = rate
            resolve_timing(p)
            problems = check_params(p)
            do_practice = bool(info["Run practice first"])
            min_practice = (p["first_event_min_s"] + p["response_window"]
                            + p["late_response_window"])
            if do_practice and practice_s <= min_practice:
                problems.append(
                    f"the practice must be longer than {min_practice:g} s so it "
                    f"can include targets (none can come in the first "
                    f"{p['first_event_min_s']:g} s or the last "
                    f"{p['response_window'] + p['late_response_window']:g} s)")
            if problems:
                show_error_dialog(problems)
                continue
            return subj, do_practice


    def open_csv(path, header):
        if os.path.exists(path):
            with open(path, newline="") as f:
                existing = next(csv.reader(f), None)
            if existing != header:
                root, ext = os.path.splitext(path)
                old = f"{root}_old-{datetime.now():%Y%m%d-%H%M%S}{ext}"
                os.rename(path, old)
                print(f"[columns have changed: moved {path} to {old}]")
        new = not os.path.exists(path)
        fh = open(path, "a", newline="")
        writer = csv.writer(fh)
        if new:
            writer.writerow(header)
        return fh, writer


    def make_writers(subj):
        tr_file, tr_writer = open_csv(data_path(subj, f"s{subj}_trials.csv"),
                                      TRIAL_FIELDS)
        sm_file, sm_writer = open_csv(data_path(subj, f"s{subj}_summary.csv"),
                                      SUMMARY_FIELDS)
        return tr_file, tr_writer, sm_file, sm_writer


    def fmt(x, d):
        return "" if x is None or x == "" else f"{x:.{d}f}"


    def build_stimuli(win, p):
        sym = visual.TextStim(win, text="", height=p["symbol_height"],
                              font=p["symbol_font"],
                              color=rgb255_to_psychopy(p["symbol_col"]),
                              pos=(0, 0), alignText="center", anchorHoriz="center")
        dot = visual.Circle(win, radius=p["placeholder_radius"],
                            fillColor=rgb255_to_psychopy(p["placeholder_col"]),
                            lineColor=None, pos=(0, 0))
        mask = visual.Circle(win, radius=p["mask_radius"],
                             fillColor=rgb255_to_psychopy(p["mask_col"]),
                             lineColor=None, pos=(0, 0))
        text = visual.TextStim(win, text="", color="black", height=24, wrapWidth=900)
        return sym, dot, mask, text


    # ---- Stream ----
    def run_stream(win, kb, stim, p, stream, duration, phase):
        """Show one block. Every response-key press is credited to one symbol:
        a target whose response window it falls in (hit), else a target whose
        late window it falls in (late), else the symbol on screen at the time
        (a false alarm if that symbol is not a target). Returns the trial rows
        and summary counts."""
        sym_stim, dot_stim, mask_stim, text = stim
        sdur = p["symbol_dur"]
        window = p["response_window"]
        late_win = p["late_response_window"]
        n_pres = len(stream)
        onsets = [s["onset"] for s in stream]
        stream_end = stream[-1]["end"] if stream else 0.0
        lookback = int(np.ceil((window + late_win) / min_soa(p))) + 1
        for s in stream:
            s["presses"] = 0
            s["first_press_rt"] = None

        n_other = n_input_errors = 0
        n_frames = 0

        kb.clearEvents()
        win.frameIntervals = []
        clock = kb.clock
        clock.reset()
        seen_presses = set()

        def guarded(fn):
            nonlocal n_input_errors
            try:
                return fn()
            except AttributeError as e:
                if not is_pyglet_mac_glitch(e):
                    raise
                n_input_errors += 1
                return []
        completed = False
        end_reason = "error"
        last_drawn = None
        loaded_symbol = None

        try:
            while clock.getTime() < duration:
                n_frames += 1
                t = clock.getTime()
                if t >= stream_end:
                    break
                i = bisect.bisect_right(onsets, t) - 1
                cur = stream[i]
                showing = (t - cur["onset"]) < sdur

                if showing:
                    if loaded_symbol != cur["symbol"]:
                        sym_stim.text = cur["symbol"]
                        loaded_symbol = cur["symbol"]
                    sym_stim.draw()
                else:
                    if p["use_mask"]:
                        mask_stim.draw()
                    if p["show_placeholder"]:
                        dot_stim.draw()
                guarded(win.flip)
                last_drawn = i

                keys = guarded(lambda: kb.getKeys(waitRelease=False))
                for k in keys:
                    press_id = (k.name, getattr(k, "tDown", None))
                    if press_id[1] is not None:
                        if press_id in seen_presses:
                            continue
                        seen_presses.add(press_id)
                    if k.name == "escape":
                        raise AbortExperiment()
                    if k.name != p["response_key"]:
                        n_other += 1
                        continue

                    t_now = clock.getTime()
                    t_press = getattr(k, "rt", None)
                    if t_press is not None and np.isfinite(t_press) and t_press < 0:
                        continue
                    if (t_press is None or not np.isfinite(t_press)
                            or t_press > t_now + 0.001):
                        t_press = t_now

                    j = bisect.bisect_right(onsets, t_press) - 1
                    if j < 0:
                        continue
                    hit_on = late_on = None
                    for cand in range(j, max(-1, j - lookback - 1), -1):
                        s = stream[cand]
                        if not s["is_target"]:
                            continue
                        dt = t_press - s["onset"]
                        if 0 <= dt <= window:
                            hit_on = s
                            break
                        if late_on is None and window < dt <= window + late_win:
                            late_on = s
                    owner = hit_on or late_on or stream[j]
                    owner["presses"] += 1
                    rt = (t_press - owner["onset"]) * 1000.0
                    if owner is hit_on:
                        if not owner["responded"]:
                            owner["responded"] = True
                            owner["rt"] = rt
                    elif owner is late_on:
                        if not owner["responded"] and owner["late_rt"] is None:
                            owner["late_rt"] = rt
                    elif not owner["is_target"] and owner["first_press_rt"] is None:
                        owner["first_press_rt"] = rt     # false alarm

            completed = True
            end_reason = "completed"

        except AbortExperiment:
            end_reason = "escape"
            raise

        finally:
            elapsed = clock.getTime()
            shown = (last_drawn + 1) if last_drawn is not None else 0

            rows, rts = [], []
            c = dict(n_targets=0, n_hits=0, n_late=0, n_fa=0, n_cr=0)
            for s in stream[:shown]:
                if s["is_target"]:
                    c["n_targets"] += 1
                    if s["responded"]:
                        outcome, rt = "hit", s["rt"]
                        c["n_hits"] += 1
                        rts.append(s["rt"])
                    else:
                        outcome, rt = "miss", None
                        c["n_late"] += s["late_rt"] is not None
                else:
                    if s["first_press_rt"] is not None:
                        outcome, rt = "false_alarm", s["first_press_rt"]
                        c["n_fa"] += 1
                    else:
                        outcome, rt = "correct_rejection", None
                        c["n_cr"] += 1
                rows.append(dict(
                    trial=s["idx"] + 1, onset_s=fmt(s["onset"], 4),
                    symbol=s["symbol"], is_target=int(s["is_target"]),
                    response=int(outcome in ("hit", "false_alarm")),
                    rt_ms=fmt(rt, 1), outcome=outcome,
                    late_rt_ms=fmt(s["late_rt"] if outcome == "miss" else None, 1),
                    n_presses=s["presses"],
                ))

            try:
                thresh = getattr(win, "refreshThreshold", None) or \
                    (1.0 / p["frmrate_expected"] * 1.5)
                n_dropped = int(sum(1 for x in win.frameIntervals if x > thresh))
            except Exception:
                n_dropped = ""

            n_nontargets = shown - c["n_targets"]
            dprime, criterion = signal_detection(c["n_hits"], c["n_targets"],
                                                 c["n_fa"], n_nontargets)
            summary = dict(
                phase=phase, completed=completed, end_reason=end_reason, rows=rows,
                n_trials=shown, n_targets=c["n_targets"],
                n_nontargets=n_nontargets, n_hits=c["n_hits"],
                n_misses=c["n_targets"] - c["n_hits"], n_late=c["n_late"],
                n_fa=c["n_fa"], n_cr=c["n_cr"],
                hit_rate=(c["n_hits"] / c["n_targets"]) if c["n_targets"] else "",
                fa_rate=(c["n_fa"] / n_nontargets) if n_nontargets else "",
                dprime=dprime, criterion=criterion,
                mean_rt=(float(np.mean(rts)) if rts else ""),
                median_rt=(float(np.median(rts)) if rts else ""),
                n_dropped=n_dropped,
            )
            # handed back even if the block was aborted or crashed
            stream_result_holder.clear()
            stream_result_holder.update(summary)

        return summary


    stream_result_holder = {}


    def performance_text(result):
        """Summary of a block's performance to show the participant."""
        n_t = result["n_targets"]
        hit_pct = f" ({100.0 * result['n_hits'] / n_t:.0f}%)" if n_t else ""
        lines = [
            "Your performance:",
            "",
            f"Repeats detected: {result['n_hits']} of {n_t}{hit_pct}",
            f"Missed: {result['n_misses'] - result['n_late']}",
            f"Pressed too late: {result['n_late']}",
            f"Presses with no repeat: {result['n_fa']}",
        ]
        if result["mean_rt"] != "":
            lines.append(f"Average response time: {result['mean_rt'] / 1000.0:.2f} s")
        return "\n".join(lines)


    def show_text(win, text, body, wait_key=True, secs=None):
        text.text = body
        for attempt in range(3):
            try:
                text.draw()
                win.flip()
                break
            except AttributeError as e:
                if not is_pyglet_mac_glitch(e):
                    raise
        if wait_key:
            while True:
                try:
                    keys = event.waitKeys()
                    break
                except AttributeError as e:
                    if not is_pyglet_mac_glitch(e):
                        raise
            if keys and "escape" in keys:
                raise AbortExperiment()
        elif secs:
            core.wait(secs)


    # ---- Main ----
    def main():
        resolve_timing(P)
        bad = check_params(P)
        if bad:
            print("\n--- PARAMETERS REJECTED ---")
            for b in bad:
                print("   ", b)
            print("---------------------------\n")
            sys.exit(1)

        # Practice length, mean ISI, main task length and target rate are set in the dialog.
        subj, do_practice = get_subject_info(P)
        print_timing(P)
        # A new random sequence every run, not tied to the subject number.
        # Each block's seed is saved in the summary, so any block can be rebuilt.
        seed = int(np.random.SeedSequence().entropy % (2 ** 32))
        rng = np.random.default_rng(seed)
        run_id = uuid.uuid4().hex[:8]

        # All sizes are in pixels, so the monitor's physical size and viewing
        # distance are not needed.
        mon = monitors.Monitor("expMonitor")
        win = visual.Window(fullscr=True, color=rgb255_to_psychopy(P["bkgd_col"]),
                            units="pix", allowGUI=False, monitor=mon)
        try:
            mon.setSizePix(list(win.size))
        except Exception:
            pass

        kb = keyboard.Keyboard()
        event.globalKeys.clear()
        P["keyboard_backend"] = str(getattr(keyboard.Keyboard, "_backend", ""))
        P["macos_pyglet_fix"] = PYGLET_MAC_FIX
        if P["keyboard_backend"] == "event":
            print("[psychtoolbox is not installed, so key presses are only timed "
                  "to the nearest screen refresh. Install it with: "
                  "pip install psychtoolbox]")

        measured = win.getActualFrameRate(nIdentical=20, nMaxFrames=100,
                                          nWarmUpFrames=10, threshold=1)
        P["frmrate_measured"] = measured if measured else P["frmrate_expected"]
        resolve_timing(P)          # re-snap durations to the measured refresh rate
        print("[timing at the measured refresh rate]")
        print_timing(P)
        win.recordFrameIntervals = True
        win.refreshThreshold = (1.0 / P["frmrate_measured"]) + 0.004

        started = datetime.now().isoformat(timespec="milliseconds")

        stim = build_stimuli(win, P)
        text = stim[3]
        tr_file, tr_writer, sm_file, sm_writer = make_writers(subj)

        instr = (
            "Visual Working Memory: Repeat Detection\n\n"
            "Letters and numbers will appear one at a time\n"
            "in the centre of the screen.\n\n"
            "Press the SPACEBAR as soon as a symbol is\n"
            f"{rule_text(P)}.\n\n"
            "Respond as quickly as you can.\n\n"
            "Press any key to begin."
        )

        try:
            show_text(win, text, instr)

            phases = []
            if do_practice:
                for k in range(max(1, int(P["practice_max_runs"]))):
                    pseed = seed + P["practice_seed_offset"] + k
                    phases.append(("practice", P["practice_duration"],
                                   np.random.default_rng(pseed), pseed))
            phases.append(("test", P["stream_duration"], rng, seed))

            practice_done = 0
            test_result = None
            n_practice_total = sum(1 for x in phases if x[0] == "practice")
            for phase, duration, prng, block_seed in phases:
                if phase == "practice":
                    if practice_done >= n_practice_total:
                        continue
                    practice_done += 1
                label = f"practice{practice_done}" if phase == "practice" else phase
                stream = build_sequence(prng, duration, P)
                problems = validate_sequence(stream, P)
                if problems:
                    print("--- SEQUENCE WARNINGS ---")
                    for x in problems:
                        print("   ", x)

                if phase == "practice":
                    show_text(win, text,
                              f"Practice: about {duration_text(P['practice_duration'])}.\n\n"
                              "Press any key to start.")
                else:
                    show_text(win, text,
                              f"Now the main task: {duration_text(P['stream_duration'])} "
                              "without a break.\n\n"
                              "Press any key to start.")

                stream_result_holder.clear()
                try:
                    run_stream(win, kb, stim, P, stream, duration, label)
                finally:
                    r = dict(stream_result_holder)
                    if r:
                        for row in r["rows"]:
                            row.update(run_id=run_id, subject=subj, phase=label)
                            tr_writer.writerow([row[k] for k in TRIAL_FIELDS])
                        tr_file.flush()
                        sm_writer.writerow([
                            run_id, subj, label, started,
                            datetime.now().isoformat(timespec="milliseconds"),
                            TASK_VERSION, block_seed,
                            f'{P["practice_duration"]:g}' if do_practice else "",
                            f'{P["isi_mean"]:.4f}', f"{duration:.3f}",
                            f"{target_rate(P):g}", target_rate_unit(P),
                            r["n_trials"], r["n_targets"], r["n_nontargets"],
                            r["n_hits"], r["n_misses"], r["n_late"],
                            r["n_fa"], r["n_cr"],
                            fmt(r["hit_rate"], 4), fmt(r["fa_rate"], 4),
                            fmt(r["dprime"], 3), fmt(r["criterion"], 3),
                            fmt(r["mean_rt"], 1), fmt(r["median_rt"], 1),
                            int(r["completed"]), r["end_reason"],
                            f'{P["symbol_height"]:g}', "",
                            f'{P["frmrate_measured"]:.2f}', r["n_dropped"],
                        ])
                        sm_file.flush()

                if phase == "test" and r:
                    test_result = r

                if phase == "practice" and r:
                    hr = r["hit_rate"]
                    n_practice = sum(1 for x in phases if x[0] == "practice")
                    retry = (hr != "" and hr < P["practice_pass_hit_rate"]
                             and practice_done < n_practice)
                    tail = ("It looks like the rule may not be clear yet, so we "
                            "will run the practice once more.\n\n"
                            f"Remember: press only when a symbol is "
                            f"{rule_text(P)}."
                            if retry else "")
                    show_text(win, text,
                              "Practice complete.\n\n"
                              f"Repeats detected: {r['n_hits']} "
                              f"of {r['n_targets']}\n"
                              f"Missed: {r['n_misses'] - r['n_late']}\n"
                              f"Pressed too late: {r['n_late']}\n"
                              f"Presses with no repeat: {r['n_fa']}\n\n"
                              + tail + "\n\nPress any key to continue.")
                    if not retry:
                        practice_done = n_practice

            show_text(win, text,
                      "End of Task\n\n"
                      + (performance_text(test_result) + "\n\n"
                         if test_result else "")
                      + "Thank you very much.")

        except AbortExperiment:
            print("\n--- ABORTED BY EXPERIMENTER (escape) ---\n")
        except Exception:
            print("\n--- RUNTIME ERROR ---")
            traceback.print_exc()
            print("---------------------\n")
        finally:
            tr_file.close()
            sm_file.close()
            win.close()
            core.quit()


    if __name__ == "__main__":
        main()

except Exception as e:
    print("\n--- CRITICAL STARTUP/IMPORT ERROR ---")
    traceback.print_exc()
    print("-------------------------------------\n")
    sys.exit(1)