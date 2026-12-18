"""Thin, parallel-safe wrapper around the ORIGINAL reverse_check.py simulators.

The original modules write their temporary netlists/logs to a single module-level TMP_DIR, so
two simulations cannot run at the same time. Each worker process here loads its own copy of the
module and points TMP_DIR to a private folder. The original files are not modified.
"""
import importlib.util
import os
import tempfile

import numpy as np

from common import CIRCUITS

_MOD = {}


def _localize_opamp_netlists(mod):
    """The OpAmp netlists .include an absolute path of the original author's machine
    (an absolute path of the original machine). Give the worker its own copy of the netlists whose
    .include points to the model file shipped in OPAMP_F/data_preparation/tech_models/.
    The original netlists are not modified."""
    import re
    model = os.path.join(CIRCUITS["opamp"]["project"], "data_preparation", "tech_models", "45nm_model.txt")
    if not os.path.exists(model):
        raise FileNotFoundError(model)
    local = os.path.join(mod.TMP_DIR, "cir_file")
    os.makedirs(local, exist_ok=True)
    for f in os.listdir(mod.CIR_DIR):
        if f.endswith(".sp"):
            txt = open(os.path.join(mod.CIR_DIR, f)).read()
            txt = re.sub(r'(?im)^\.include\s+"?[^"\n]*45nm_model\.txt"?', f'.include "{model}"', txt)
            open(os.path.join(local, f), "w").write(txt)
    mod.CIR_DIR = local
    _interpolate_opamp_ugbw_pm(mod)


def _read_xy(path):
    rows = []
    for line in open(path):
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return rows


def _interpolate_opamp_ugbw_pm(mod):
    """Interpolated extraction. The original OpAmp extraction (reverse_check._ADC_GBW/_PM) returns the AC-sweep
    point closest to the 0 dB crossing, so UGBW is quantised to the sweep grid (10 points/decade,
    i.e. up to ~12 % error) and PM is read at that quantised frequency. The stored dataset values are
    continuous (e.g. 6.524 MHz stored vs 6.310 MHz = 10^6.8 re-simulated). Here the crossing is
    interpolated linearly in log-frequency, and the phase is interpolated at that exact frequency.
    Gain, CMRR, PSRR and power are unchanged (they already match the dataset exactly)."""
    import math

    def adc_gbw():
        data = _read_xy(os.path.join(mod.TMP_DIR, "output", "opamp_bandwidth_tmp.log"))
        if not data:
            raise ValueError("No numeric data parsed from bandwidth log.")
        adc = data[0][1]
        for (f0, m0), (f1, m1) in zip(data[:-1], data[1:]):
            if m0 >= 0 > m1 and f0 > 0 and f1 > 0:
                lf = math.log10(f0) + (math.log10(f1) - math.log10(f0)) * m0 / (m0 - m1)
                ugbw = 10 ** lf
                return [adc, ugbw], ugbw
        ugbw = min(data, key=lambda r: abs(r[1]))[0]      # no crossing: same fallback as the original
        return [adc, ugbw], ugbw

    def pm(phi, tol_rel=1e-6):
        data = _read_xy(os.path.join(mod.TMP_DIR, "output", "opamp_phase_tmp.log"))
        if not data:
            return None
        for (f0, p0), (f1, p1) in zip(data[:-1], data[1:]):
            if f0 <= phi <= f1 and f0 > 0:
                if abs(p1 - p0) < math.pi:               # no phase wrap between the two points
                    t = (math.log10(phi) - math.log10(f0)) / (math.log10(f1) - math.log10(f0) + 1e-30)
                    ph = p0 + t * (p1 - p0)
                else:
                    ph = p0 if (phi - f0) <= (f1 - phi) else p1
                return 180.0 - abs(57.29577 * ph)
        f, ph = min(data, key=lambda r: abs(r[0] - phi))
        return 180.0 - abs(57.29577 * ph)

    mod._ADC_GBW = adc_gbw
    mod._PM = pm


def _load(circuit):
    if circuit not in _MOD:
        path = CIRCUITS[circuit]["reverse_check"]
        spec = importlib.util.spec_from_file_location(f"reverse_check_{circuit}_{os.getpid()}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.TMP_DIR = tempfile.mkdtemp(prefix=f"r1_{circuit}_{os.getpid()}_")
        if circuit == "opamp":
            _localize_opamp_netlists(mod)
        else:
            # The Miller script re-copies the model files to a SHARED folder (/tmp/ota_models) before
            # every simulation; with parallel workers ngspice could read a half-written model file
            # (observed: ~28 % wrong results). Each worker gets its own model folder.
            mod.TECH_DST = os.path.join(mod.TMP_DIR, "models")
        _MOD[circuit] = mod
    return _MOD[circuit]


RAW_LEN = {"miller": 6, "opamp": 8}   # number of values returned by each get_tmpnorm()


def simulate(circuit, params, raw=False):
    """params: full parameter vector (14 for Miller, 12 for OpAmp, in dataset units).
    Returns the 6 specs [Gain, UGBW, PM, CMRR, PSRR, Power] (raw=True: every value returned by
    get_tmpnorm, i.e. 8 for the OpAmp incl. settling time and offset); failures return zeros."""
    mod = _load(circuit)
    try:
        res = mod.get_tmpnorm([float(v) for v in params])
        res = [0.0 if r is None else float(r) for r in res]
        return np.array(res if raw else [res[i] for i in CIRCUITS[circuit]["sim_keep"]])
    except Exception as exc:  # unconverged / missing output -> counted as a failed design
        print(f"  simulation failed ({type(exc).__name__}: {exc})")
        return np.zeros(RAW_LEN[circuit] if raw else 6)


def _worker(args):
    circuit, idx, params, raw = args
    return idx, simulate(circuit, params, raw)


def simulate_many(circuit, P, n_workers=None, progress_every=50, partial_path=None, raw=False):
    """Simulate rows of P in parallel. If partial_path is given, results are appended there as
    they arrive and already-finished rows are skipped on restart."""
    from multiprocessing import Pool

    width = RAW_LEN[circuit] if raw else 6
    done = {}
    if partial_path and os.path.exists(partial_path):
        for line in open(partial_path):
            parts = line.strip().split(",")
            if len(parts) == width + 1:
                done[int(parts[0])] = np.array([float(v) for v in parts[1:]])
    todo = [(circuit, i, P[i], raw) for i in range(len(P)) if i not in done]
    if todo:
        fh = open(partial_path, "a") if partial_path else None
        with Pool(n_workers or max(1, os.cpu_count() - 1)) as pool:
            for k, (i, s) in enumerate(pool.imap_unordered(_worker, todo), 1):
                done[i] = s
                if fh:
                    fh.write(f"{i}," + ",".join(f"{v:.8e}" for v in s) + "\n")
                    fh.flush()
                if k % progress_every == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)} simulated")
        if fh:
            fh.close()
    return np.array([done[i] for i in range(len(P))])
