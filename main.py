#!/usr/bin/env python3
# -- coding: utf-8 --
"""
CW Laser + Spectrum Analyzer (E4401B) automation with trace logging & plotting.

Features
Laser over TCPIP VISA (uses your working address)
SA over GPIB VISA
Alternates laser HIGH(ON)/LOW(OFF), 100 iterations
For each state: trigger single sweep centered at 20 GHz, read marker at 20 GHz, read full TRACE
Per-iteration background = mean(OFF trace)
Log CSV: metadata + marker + background_mean + (peak - background)
Save averaged ON/OFF traces (across all iterations)
Generate plot: ON vs OFF averaged curves together

Run:  pip install pyvisa matplotlib numpy
      python cw_sa_automation_with_plots.py
"""

import csv
import datetime as dt
import time
import pyvisa
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# CONFIG
# ==============================
LASER_ADDR = "TCPIP0::100.65.18.89::inst0::INSTR"  # your laser
SA_ADDR    = "GPIB1::18::INSTR"                    # change if needed

LASER_POWER_UNIT_CMD = ":SOUR0:POW:UNIT W"  # keep Watts to match values
LASER_LOW_W  = 1e-3      # 1 mW  (OFF / background)
LASER_HIGH_W = 16e-3     # 16 mW (ON  / peak)

ITERATIONS = 100
SETTLE_S   = 0.3         # wait after changing laser power

# Spectrum analyzer params
SA_CENTER  = "20MHz"
SA_SPAN    = "100Hz"
SA_RBW     = "10Hz"
SA_VBW     = "10Hz"
SA_SWT     = "AUTO"
SA_ATT     = "AUTO"
SA_REF     = "0 dBm"

# Output
CSV_PATH = "sa_log.csv"
AVG_TRACE_NPY_ON  = "avg_on_trace.npy"
AVG_TRACE_NPY_OFF = "avg_off_trace.npy"
AVG_PLOT_PNG = "on_off_averaged_plot.png"

# ==============================
# Helpers
# ==============================

def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")

def init_sa(sa):
    sa.write(":SYST:PRES")
    sa.write(f":FREQ:CENT {SA_CENTER}")
    sa.write(f":SPAN {SA_SPAN}")
    sa.write(f":BAND {SA_RBW}")
    sa.write(f":BAND:VID {SA_VBW}")
    if SA_SWT.upper() == "AUTO":
        sa.write(":SWE:TIME AUTO")
    else:
        sa.write(f":SWE:TIME {SA_SWT}")
    if SA_ATT.upper() == "AUTO":
        sa.write(":POW:ATT AUTO")
    else:
        sa.write(f":POW:ATT {SA_ATT}")
    sa.write(f":DISP:WIND:TRAC:Y:RLEV {SA_REF}")
    sa.write(":CALC:MARK1 ON")
    sa.write(f":CALC:MARK1:X {SA_CENTER}")

    # Query params for logging
    params = {
        "SA_center": sa.query(":FREQ:CENT?").strip(),
        "SA_span": sa.query(":SPAN?").strip(),
        "SA_RBW": sa.query(":BAND?").strip(),
        "SA_VBW": sa.query(":BAND:VID?").strip(),
        "SA_sweeptime": sa.query(":SWE:TIME?").strip(),
        "SA_atten": sa.query(":POW:ATT?").strip(),
        "SA_ref": sa.query(":DISP:WIND:TRAC:Y:RLEV?").strip(),
        "SA_points": int(float(sa.query(":SWE:POIN?").strip()))
    }
    # Frequency axis
    f_start = float(sa.query(":FREQ:STAR?").strip())
    f_stop  = float(sa.query(":FREQ:STOP?").strip())
    params["f_start"] = f_start
    params["f_stop"] = f_stop
    return params

def read_marker(sa):
    sa.write(":INIT;*WAI")
    sa.write(f":CALC:MARK1:X {SA_CENTER}")
    return sa.query(":CALC:MARK1:Y?").strip()

def read_trace(sa, npts):
    # Returns numpy array of floats in dBm (Y values)
    data = sa.query(":TRAC? TRACE1").strip()
    # Typically comma-separated floats
    arr = np.array([float(x) for x in data.split(",")], dtype=float)
    # If instrument returns not exactly npts, pad or trim for robustness
    if arr.size < npts:
        arr = np.pad(arr, (0, npts - arr.size), constant_values=np.nan)
    elif arr.size > npts:
        arr = arr[:npts]
    return arr

def safe_query(inst, cmd):
    for _ in range(2):
        try:
            return inst.query(cmd).strip()
        except Exception:
            time.sleep(0.1)
    return ""

def make_freq_axis(f_start, f_stop, npts):
    return np.linspace(f_start, f_stop, npts)  # Hz

# ==============================
# Main
# ==============================

def main():
    rm = pyvisa.ResourceManager()

    # Laser
    laser = rm.open_resource(LASER_ADDR, timeout=5000)
    print("Laser:", safe_query(laser, "*IDN?"))
    while True:
        err = safe_query(laser, ":SYST:ERR?")
        if not err or err.startswith("+0") or err.startswith("0"):
            break
        print("Laser previous error:", err)

    laser.write(LASER_POWER_UNIT_CMD)
    laser.write(":SOUR0:POW:STAT 1")  # output ON

    # Try to get laser freq/wavelength for logging
    laser_freq = ""
    for q in (":SOUR0:FREQ?", ":SOUR:FREQ?", ":SOUR0:WAV?", ":SOUR:WAV?"):
        try:
            laser_freq = laser.query(q).strip()
            if laser_freq:
                break
        except Exception:
            pass
    if not laser_freq:
        laser_freq = "UNKNOWN"

    # Spectrum analyzer
    sa = rm.open_resource(SA_ADDR, timeout=10000)
    print("Spectrum Analyzer:", safe_query(sa, "*IDN?"))

    sa_params = init_sa(sa)
    npts = sa_params["SA_points"]
    f_axis = make_freq_axis(sa_params["f_start"], sa_params["f_stop"], npts)  # Hz

    # Accumulators for averaged traces
    sum_on  = np.zeros(npts, dtype=float)
    sum_off = np.zeros(npts, dtype=float)
    count_on = 0
    count_off = 0

    with open(CSV_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "start_time","end_time","laser_freq",
            "laser_intensity_mode","laser_intensity_value",
            "SA_center","SA_span","SA_RBW","SA_VBW",
            "SA_sweeptime","SA_atten","SA_ref",
            "marker_freq_GHz","marker_amp_dBm","bkg_mean_dBm","peak_minus_bkg_dB","iteration"
        ])

        print(f"Starting {ITERATIONS} iterations...")

        for i in range(1, ITERATIONS + 1):
            # ---------- ON (MAX) ----------
            laser.write(f":SOUR0:POW:LEV {LASER_HIGH_W}")
            time.sleep(SETTLE_S)
            t0 = now_iso()
            y_on_marker = read_marker(sa)      # dBm (string)
            trace_on = read_trace(sa, npts)    # numpy array dBm
            t1 = now_iso()
            sum_on += trace_on
            count_on += 1

            # ---------- OFF (MIN, background) ----------
            laser.write(f":SOUR0:POW:LEV {LASER_LOW_W}")
            time.sleep(SETTLE_S)
            t2 = now_iso()
            y_off_marker = read_marker(sa)
            trace_off = read_trace(sa, npts)
            t3 = now_iso()
            sum_off += trace_off
            count_off += 1

            # Per-iteration background mean (across the OFF trace points)
            bkg_mean = float(np.nanmean(trace_off))
            # Peak-minus-background: use the ON marker as "peak"
            peak_minus_bkg = float(y_on_marker) - bkg_mean if y_on_marker.replace('.','',1).replace('-','',1).isdigit() else np.nan

            # Log two rows, including bkg stats on each row for clarity
            w.writerow([t0, t1, laser_freq, "MAX", f"{LASER_HIGH_W} W",
                        sa_params["SA_center"], sa_params["SA_span"], sa_params["SA_RBW"],
                        sa_params["SA_VBW"], sa_params["SA_sweeptime"], sa_params["SA_atten"],
                        sa_params["SA_ref"], "20", y_on_marker, f"{bkg_mean:.6f}", f"{peak_minus_bkg:.6f}", i])

            w.writerow([t2, t3, laser_freq, "MIN", f"{LASER_LOW_W} W",
                        sa_params["SA_center"], sa_params["SA_span"], sa_params["SA_RBW"],
                        sa_params["SA_VBW"], sa_params["SA_sweeptime"], sa_params["SA_atten"],
                        sa_params["SA_ref"], "20", y_off_marker, f"{bkg_mean:.6f}", f"{peak_minus_bkg:.6f}", i])

            print(f"[{i:03d}] ON  marker={y_on_marker} dBm, OFF marker={y_off_marker} dBm, bkg_mean={bkg_mean:.3f} dBm, peak-bkg={peak_minus_bkg:.3f} dB")

    # Average traces across all iterations
    avg_on  = sum_on  / max(1, count_on)
    avg_off = sum_off / max(1, count_off)

    # Save averages
    np.save(AVG_TRACE_NPY_ON,  avg_on)
    np.save(AVG_TRACE_NPY_OFF, avg_off)

    # Plot averaged ON vs OFF together (frequency in GHz on x-axis)
    freq_GHz = f_axis / 1e9
    plt.figure()
    plt.plot(freq_GHz, avg_on,  label="ON avg")
    plt.plot(freq_GHz, avg_off, label="OFF avg")
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Amplitude (dBm)")
    plt.title("Averaged Traces: Light ON vs OFF")
    plt.legend()
    plt.tight_layout()
    plt.savefig(AVG_PLOT_PNG, dpi=150)

    # Return laser to LOW and close
    try:
        laser.write(f":SOUR0:POW:LEV {LASER_LOW_W}")
    except Exception:
        pass

    print("Saved:", CSV_PATH, AVG_TRACE_NPY_ON, AVG_TRACE_NPY_OFF, AVG_PLOT_PNG)

    sa.close()
    laser.close()
    rm.close()

if __name__ == "__main__":
    main()