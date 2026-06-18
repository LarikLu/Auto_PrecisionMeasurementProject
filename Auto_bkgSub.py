# Name: Larik Lu, Cundiff Lab
# Date: Jan 22, 2026
# Last updated: March 13, 2026

import datetime as dt
import time
import csv
import os
import pyvisa
import numpy as np

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------- CONFIGURATION --------------------
LASER_ADDR = "TCPIP0::100.65.18.89::inst0::INSTR"
SA_ADDR    = "GPIB1::18::INSTR"

LASER_LOW_W  = 1e-3        # 1 mW (OFF)
LASER_HIGH_W = 16e-3       # 16 mW (ON)
LASER_WAVELENGTH = 1550    # nm
WAIT_AFTER_POWER = 10.0     # seconds after power change
TOTAL_SWITCHES = 20       # total ON/OFF toggles = 10 ON/OFF pairs

SA_CENTER  = "451.1MHz"
SA_SPAN    = "800Hz"
SA_RBW     = "10Hz"
SA_VBW     = "10Hz"
SA_SWT     = "AUTO"
SA_ATT     = "AUTO"
SA_REF     = "-70dBm"

POWER_WINDOW1_HZ = 70 # center +- window/2
WINDOW1_OFFSET_HZ = 0

EDGE_BW_HZ = 50
# -------------------------------------------------------


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def log_write(logf, msg):
    line = f"[{now_iso()}] {msg}"
    print(line)
    logf.write(line + "\n")
    logf.flush()


def setup_spectrum_analyzer(sa):
    sa.write(":SYST:PRES")
    sa.write("UNIT:POW DBM")
    sa.write(f":FREQ:CENT {SA_CENTER}")
    sa.write(f":FREQ:SPAN {SA_SPAN}")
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
    sa.write(":CALC:MARK1:MODE POS")
    sa.write(f":CALC:MARK1:X {SA_CENTER}")

    try:
        sa.timeout = int(float(sa.query(":SWE:TIME?")) * 2000)
    except Exception:
        sa.timeout = 10000


def plot_from_csv(csv_path, run_dir):
    df = pd.read_csv(csv_path)

    x = df["pair_index"].to_numpy()

    # ---------- Figure 1: background-subtracted ----------
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(x, df["on_window_sum_mw_sub"], "o-", label="On window (sub)")
    ax.plot(x, df["off_window_sum_mw_sub"], "x-", label="Off window (sub)")

    ax.set_title("Background-subtracted Window Sums")
    ax.set_xlabel("Pair Index")
    ax.set_ylabel("Power (mW)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plot_window_sub.png"), dpi=200)
    plt.close(fig)

    # ---------- Figure 2: raw window sums ----------
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(x, df["on_window_sum_mw"], "o-", label="On window (raw)")
    ax.plot(x, df["off_window_sum_mw"], "x-", label="Off window (raw)")

    ax.set_title("Raw Window Sums")
    ax.set_xlabel("Pair Index")
    ax.set_ylabel("Power (mW)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plot_window_raw.png"), dpi=200)
    plt.close(fig)


def single_sweep(sa):
    """
    Perform one spectrum-analyzer sweep and compute marker/background/window metrics.

    Procedure:
    1. Trigger a sweep and wait for completion (*OPC?).
    2. Read marker amplitude (dBm) and marker frequency (Hz).
    3. Read the full trace (dBm) and reconstruct the frequency axis from FREQ:STAR/STOP.
    4. Estimate background as the median linear power (mW) in the two edge bands:
       [f_min, f_min + EDGE_BW_HZ] U [f_max - EDGE_BW_HZ, f_max].
    5. Compute a windowed power sum in linear power (mW) over a window centered at
       (marker_x_hz + Offset) with total width POWER_WINDOW1_HZ.
    6. Compute background-subtracted window sum:
       window_sum_mw_1_sub = window_sum_mw_1 - background_median_mw * n_points_in_window.

    Parameters
    ----------
    sa : pyvisa.resources.MessageBasedResource
        Open VISA resource for the spectrum analyzer.

    Returns
    -------
    tuple
        A 6-element tuple:
        (
            marker_amp_mw,         # float, marker amplitude converted from dBm to mW
            background_median_mw,  # float, median background power in edge bands (mW)
            window_sum_mw_1,       # float, raw summed power in the analysis window (mW)
            window_sum_mw_1_sub,   # float, background-subtracted window sum (mW)
            freqs,                 # np.ndarray, frequency axis in Hz
            trace_dbm,             # np.ndarray, trace power in dBm
        )

    Notes
    -----
    - Power conversion uses: mW = 10 ** (dBm / 10).
    - The window center currently includes a +60 Hz offset relative to the marker
      (i.e., marker_x_hz + 60). If this is not intentional, change it to marker_x_hz.
    """

    sa.write("INIT:IMM")
    sa.query("*OPC?")

    marker_amp_dbm = float(sa.query(":CALC:MARK1:Y?"))
    marker_amp_mw = 10 ** (marker_amp_dbm / 10)
    marker_x_hz = float(sa.query(":CALC:MARK1:X?"))

    trace_str = sa.query(":TRAC? TRACE1")
    trace_dbm = np.fromstring(trace_str, sep=",")

    freq_start = float(sa.query(":FREQ:STAR?"))
    freq_stop = float(sa.query(":FREQ:STOP?"))
    num_points = len(trace_dbm)
    freqs = np.linspace(freq_start, freq_stop, num_points)

    # background
    f_min = freqs[0]
    f_max = freqs[-1]

    edge_mask = (freqs <= (f_min + EDGE_BW_HZ)) | (freqs >= (f_max - EDGE_BW_HZ))
    edge_mw = 10 ** (trace_dbm[edge_mask] / 10.0)
    background_median_mw = float(np.median(edge_mw))


    # Window 1
    half_window_1 = POWER_WINDOW1_HZ / 2.0
    window_mask_1 = np.abs(freqs - (marker_x_hz + WINDOW1_OFFSET_HZ)) <= half_window_1
    window_trace_mw_1 = 10 ** (trace_dbm[window_mask_1] / 10)
    window_sum_mw_1 = np.sum(window_trace_mw_1)
    n_points_1 = int(window_trace_mw_1.size)
    window_sum_mw_1_sub = window_sum_mw_1 - (background_median_mw * n_points_1)



    return (
        marker_amp_mw,
        background_median_mw,
        window_sum_mw_1,
        window_sum_mw_1_sub,
        freqs,
        trace_dbm,
    )


def ensure_csv_header(path):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow([
                "pair_index",
                "timestamp_on",
                "on_marker_mw",
                "on_bkg_median_mw",
                "on_window_sum_mw",
                "on_window_sum_mw_sub",
                "timestamp_off",
                "off_marker_mw",
                "off_bkg_median_mw",
                "off_window_sum_mw",
                "off_window_sum_mw_sub",
            ])


def get_next_run_number(base_dir):
    existing_runs = [d for d in os.listdir(base_dir) if d.startswith("run_")]
    if not existing_runs:
        return 1
    nums = []
    for d in existing_runs:
        try:
            nums.append(int(d.split("_")[1]))
        except Exception:
            continue
    return max(nums) + 1 if nums else 1


def save_spectrum_csv(path, freqs, trace_dbm):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["freq_Hz", "power_dBm", "power_mW"])
        for f_hz, p_dbm in zip(freqs, trace_dbm):
            writer.writerow([f_hz, p_dbm, 10 ** (p_dbm / 10.0)])


def main():
    start_time = dt.datetime.now()
    date_str = start_time.strftime("%Y-%m-%d")

    base_dir = os.path.join("experiments", date_str)
    os.makedirs(base_dir, exist_ok=True)

    run_number = get_next_run_number(base_dir)
    run_dir = os.path.join(base_dir, f"run_{run_number:02d}")
    os.makedirs(run_dir, exist_ok=True)

    spectra_base_dir = os.path.join(run_dir, "spectra")
    os.makedirs(spectra_base_dir, exist_ok=True)

    CSV_PATH = os.path.join(run_dir, f"sa_on_off_pairs_run_{run_number:02d}.csv")
    LOG_PATH = os.path.join(run_dir, f"experiment_log_run_{run_number:02d}.txt")

    rm = pyvisa.ResourceManager()
    laser = rm.open_resource(LASER_ADDR)
    sa = rm.open_resource(SA_ADDR)

    laser.write(f":SOUR0:WAV {LASER_WAVELENGTH}NM")

    with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as logf:
        log_write(logf, "Experiment started")
        log_write(logf, f"Operator: Larik Lu")
        log_write(logf, f"Date folder: {base_dir}")
        log_write(logf, f"Run number: {run_number:02d}")
        log_write(logf, f"Laser address: {LASER_ADDR}")
        log_write(logf, f"Spectrum Analyzer address: {SA_ADDR}")
        log_write(logf, f"SA parameters: Center={SA_CENTER}, Span={SA_SPAN}, RBW={SA_RBW}, VBW={SA_VBW}, Ref={SA_REF}")
        log_write(logf, f"Laser settings: Low={LASER_LOW_W} W, High={LASER_HIGH_W} W, Wavelength={LASER_WAVELENGTH} nm")
        log_write(logf, f"Wait after power change: {WAIT_AFTER_POWER} s, Total switches: {TOTAL_SWITCHES}")
        log_write(logf, f"Results CSV: {CSV_PATH}")
        log_write(logf, f"Spectrum saving: enabled (full trace per sweep)")

        log_write(logf,
                  f"Background (per sweep) edge bands: [f_min, f_min+{EDGE_BW_HZ / 1e3:.0f} kHz] U [f_max-{EDGE_BW_HZ / 1e3:.0f} kHz, f_max]")
        log_write(logf,
                  "Background estimator: median in linear power domain (mW) over points in edge bands; trace dBm -> mW via 10**(dBm/10)")
        log_write(logf,
                  "Window background subtraction: window_sum_mW_sub = sum(window_mW) - bkg_median_mW * n_points_in_window")
        log_write(logf,
                  f"Additional calculations: background medium, marker-window (±{POWER_WINDOW1_HZ / 2:.0f} Hz) sum")
        log_write(logf, "------------------------------------------------------------")

        try:
            setup_spectrum_analyzer(sa)
            ensure_csv_header(CSV_PATH)
            pairs = TOTAL_SWITCHES // 2

            for pair_idx in range(1, pairs + 1):
                pair_dir = os.path.join(spectra_base_dir, f"pair_{pair_idx:03d}")
                os.makedirs(pair_dir, exist_ok=True)

                # ON measurement
                laser.write(f"sour0:pow:stat 1")
                laser.write(f":SOUR0:POW:LEV {LASER_HIGH_W}")
                time.sleep(WAIT_AFTER_POWER)
                (
                    on_marker_amp_mw,
                    on_background_median_mw,
                    on_window_sum_mw_1,
                    on_window_sum_mw_1_sub,
                    freqs_on,
                    trace_dbm_on,
                ) = single_sweep(sa)
                save_spectrum_csv(os.path.join(pair_dir, "on_spectrum.csv"), freqs_on, trace_dbm_on)

                # OFF measurement
                laser.write(f":SOUR0:POW:LEV {LASER_LOW_W}")
                # laser.write(f"sour0:pow:stat 0")
                time.sleep(WAIT_AFTER_POWER)
                (
                    off_marker_amp_mw,
                    off_background_median_mw,
                    off_window_sum_mw_1,
                    off_window_sum_mw_1_sub,
                    freqs_off,
                    trace_dbm_off,
                ) = single_sweep(sa)
                save_spectrum_csv(os.path.join(pair_dir, "off_spectrum.csv"), freqs_off, trace_dbm_off)

                # Write into CSV
                with open(CSV_PATH, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        pair_idx,
                        now_iso(),
                        on_marker_amp_mw,
                        on_background_median_mw,
                        on_window_sum_mw_1,
                        on_window_sum_mw_1_sub,
                        now_iso(),
                        off_marker_amp_mw,
                        off_background_median_mw,
                        off_window_sum_mw_1,
                        off_window_sum_mw_1_sub,
                    ])

            log_write(logf, "Experiment completed")

        except KeyboardInterrupt:
            log_write(logf, "Experiment manually stopped")

        except Exception as e:
            log_write(logf, f"ERROR: {repr(e)}")

        finally:
            try:
                if laser is not None:
                    laser.write(f":SOUR0:POW:LEV {LASER_LOW_W}")
                    laser.close()
            except Exception:
                pass

            try:
                if sa is not None:
                    sa.close()
            except Exception:
                pass

            log_write(logf, "Connections closed")
            log_write(logf, f"End time: {now_iso()}")

    return run_dir, CSV_PATH


if __name__ == "__main__":
    run_dir, CSV_PATH = main()
    plot_from_csv(CSV_PATH, run_dir)

