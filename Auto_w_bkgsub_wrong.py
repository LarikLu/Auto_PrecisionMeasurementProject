# Name: Larik Lu, Cundiff Lab
# Date: Jan 21th, 2026

import datetime as dt
import time
import csv
import os
import pyvisa
import numpy as np

# -------------------- CONFIGURATION --------------------
LASER_ADDR = "TCPIP0::100.65.18.89::inst0::INSTR"
SA_ADDR    = "GPIB1::18::INSTR"

LASER_LOW_W  = 1e-3        # 1 mW (OFF)
LASER_HIGH_W = 16e-3       # 16 mW (ON)
LASER_WAVELENGTH = 1550    # nm
WAIT_AFTER_POWER = 4.0     # seconds after power change
TOTAL_SWITCHES = 100       # total ON/OFF toggles = 50 ON/OFF pairs

SA_CENTER  = "501.1MHz"
SA_SPAN    = "50kHz"
SA_RBW     = "10Hz"
SA_VBW     = "10Hz"
SA_SWT     = "AUTO"
SA_ATT     = "AUTO"
SA_REF     = "-70dBm"

POWER_WINDOW1_HZ = 20e3  # ±10 kHz around the marker
POWER_WINDOW2_HZ = 10e3  # ±5 kHz
POWER_WINDOW3_HZ = 5e3   # ±2.5 kHz
POWER_WINDOW4_HZ = 2e3   # ±1 kHz
POWER_WINDOW5_HZ = 1e3   # ±0.5 kHz

BACKGROUND_EDGE_BAND_HZ = 10e3  # [f_min, f_min+10kHz] and [f_max-10kHz, f_max]
# -------------------------------------------------------


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def log_write(logf, msg):
    line = f"[{now_iso()}] {msg}"
    print(line)
    logf.write(line + "\n")
    logf.flush()


def setup_spectrum_analyzer(sa):
    sa.write("UNIT:POW DBM")
    sa.write(":SYST:PRES")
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


def _compute_background_median_mw(freqs_hz, trace_dbm, f_start_hz, f_stop_hz):
    """
    Background definition:
      [f_min, f_min + 10 kHz] U [f_max - 10 kHz, f_max]
    Statistic:
      median in linear power domain (mW).
    """
    trace_mw = 10 ** (trace_dbm / 10.0)

    left_mask = (freqs_hz >= f_start_hz) & (freqs_hz <= (f_start_hz + BACKGROUND_EDGE_BAND_HZ))
    right_mask = (freqs_hz >= (f_stop_hz - BACKGROUND_EDGE_BAND_HZ)) & (freqs_hz <= f_stop_hz)
    bg_mask = left_mask | right_mask

    bg_vals = trace_mw[bg_mask]
    if bg_vals.size == 0:
        # Fallback: median over entire trace (still in mW)
        return float(np.median(trace_mw))

    return float(np.median(bg_vals))


def _window_net_mw(freqs_hz, trace_dbm, center_hz, window_hz, bg_per_point_mw):
    """
    Window net power:
      sum(window points in mW) - N_points * bg_per_point_mW
    """
    trace_mw = 10 ** (trace_dbm / 10.0)
    half = window_hz / 2.0
    mask = np.abs(freqs_hz - center_hz) <= half
    n = int(np.sum(mask))
    if n == 0:
        return 0.0
    return float(np.sum(trace_mw[mask]) - n * bg_per_point_mw)


def single_sweep(sa):
    """
    Performs one sweep and returns:
      - marker_amp_mw: marker power (mW)
      - background_median_mw: background per-point power (mW), median over span edges
      - window_net_mw_1: net power within POWER_WINDOW1_HZ (mW)
      - window_net_mw_2: net power within POWER_WINDOW2_HZ (mW)
      - window_net_mw_3: net power within POWER_WINDOW3_HZ (mW)
      - window_net_mw_4: net power within POWER_WINDOW4_HZ (mW)
      - window_net_mw_5: net power within POWER_WINDOW5_HZ (mW)
      - freqs: frequency axis (Hz)
      - trace_dbm: sweep trace (dBm)
    """
    sa.write("INIT:IMM")
    sa.query("*OPC?")

    marker_amp_dbm = float(sa.query(":CALC:MARK1:Y?"))
    marker_amp_mw = 10 ** (marker_amp_dbm / 10.0)
    marker_x_hz = float(sa.query(":CALC:MARK1:X?"))

    trace_str = sa.query(":TRAC? TRACE1")
    trace_dbm = np.fromstring(trace_str, sep=",")

    freq_start = float(sa.query(":FREQ:STAR?"))
    freq_stop = float(sa.query(":FREQ:STOP?"))
    num_points = len(trace_dbm)
    freqs = np.linspace(freq_start, freq_stop, num_points)

    background_median_mw = _compute_background_median_mw(
        freqs_hz=freqs,
        trace_dbm=trace_dbm,
        f_start_hz=freq_start,
        f_stop_hz=freq_stop,
    )

    window_net_mw_1 = _window_net_mw(freqs, trace_dbm, marker_x_hz, POWER_WINDOW1_HZ, background_median_mw)
    window_net_mw_2 = _window_net_mw(freqs, trace_dbm, marker_x_hz, POWER_WINDOW2_HZ, background_median_mw)
    window_net_mw_3 = _window_net_mw(freqs, trace_dbm, marker_x_hz, POWER_WINDOW3_HZ, background_median_mw)
    window_net_mw_4 = _window_net_mw(freqs, trace_dbm, marker_x_hz, POWER_WINDOW4_HZ, background_median_mw)
    window_net_mw_5 = _window_net_mw(freqs, trace_dbm, marker_x_hz, POWER_WINDOW5_HZ, background_median_mw)

    return (
        marker_amp_mw,
        background_median_mw,
        window_net_mw_1,
        window_net_mw_2,
        window_net_mw_3,
        window_net_mw_4,
        window_net_mw_5,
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
                "on_background_median_mw",
                "on_window20kHz_net_mw",
                "on_window10kHz_net_mw",
                "on_window5kHz_net_mw",
                "on_window2kHz_net_mw",
                "on_window1kHz_net_mw",
                "timestamp_off",
                "off_marker_mw",
                "off_background_median_mw",
                "off_window20kHz_net_mw",
                "off_window10kHz_net_mw",
                "off_window5kHz_net_mw",
                "off_window2kHz_net_mw",
                "off_window1kHz_net_mw",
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
        log_write(logf, "Operator: Larik Lu")
        log_write(logf, f"Date folder: {base_dir}")
        log_write(logf, f"Run number: {run_number:02d}")
        log_write(logf, f"Laser address: {LASER_ADDR}")
        log_write(logf, f"Spectrum Analyzer address: {SA_ADDR}")
        log_write(logf, f"SA parameters: Center={SA_CENTER}, Span={SA_SPAN}, RBW={SA_RBW}, VBW={SA_VBW}, Ref={SA_REF}")
        log_write(logf, f"Laser settings: Low={LASER_LOW_W} W, High={LASER_HIGH_W} W, Wavelength={LASER_WAVELENGTH} nm")
        log_write(logf, f"Wait after power change: {WAIT_AFTER_POWER} s, Total switches: {TOTAL_SWITCHES}")
        log_write(logf, f"Results CSV: {CSV_PATH}")
        log_write(logf, "Spectrum saving: enabled (full trace per sweep)")
        log_write(logf, f"Background definition: [f_min, f_min + {BACKGROUND_EDGE_BAND_HZ/1e3:.0f} kHz], "
                         f"[f_max - {BACKGROUND_EDGE_BAND_HZ/1e3:.0f} kHz, f_max]")
        log_write(logf, "Background statistic: median in linear power domain (mW)")
        log_write(logf, f"Additional calculations: window net power (±{POWER_WINDOW1_HZ / 2:.0f} Hz)")
        log_write(logf, f"Additional calculations: window net power (±{POWER_WINDOW2_HZ / 2:.0f} Hz)")
        log_write(logf, f"Additional calculations: window net power (±{POWER_WINDOW3_HZ / 2:.0f} Hz)")
        log_write(logf, f"Additional calculations: window net power (±{POWER_WINDOW4_HZ / 2:.0f} Hz)")
        log_write(logf, f"Additional calculations: window net power (±{POWER_WINDOW5_HZ / 2:.0f} Hz)")
        log_write(logf, "------------------------------------------------------------")

        try:
            setup_spectrum_analyzer(sa)
            ensure_csv_header(CSV_PATH)
            pairs = TOTAL_SWITCHES // 2

            for pair_idx in range(1, pairs + 1):
                pair_dir = os.path.join(spectra_base_dir, f"pair_{pair_idx:03d}")
                os.makedirs(pair_dir, exist_ok=True)

                # ON measurement
                laser.write(f":SOUR0:POW:LEV {LASER_HIGH_W}")
                time.sleep(WAIT_AFTER_POWER)
                (
                    on_marker_mw,
                    on_bg_median_mw,
                    on_window20k_net_mw,
                    on_window10k_net_mw,
                    on_window5k_net_mw,
                    on_window2k_net_mw,
                    on_window1k_net_mw,
                    freqs_on,
                    trace_dbm_on,
                ) = single_sweep(sa)
                save_spectrum_csv(os.path.join(pair_dir, "on_spectrum.csv"), freqs_on, trace_dbm_on)

                # OFF measurement
                laser.write(f":SOUR0:POW:LEV {LASER_LOW_W}")
                time.sleep(WAIT_AFTER_POWER)
                (
                    off_marker_mw,
                    off_bg_median_mw,
                    off_window20k_net_mw,
                    off_window10k_net_mw,
                    off_window5k_net_mw,
                    off_window2k_net_mw,
                    off_window1k_net_mw,
                    freqs_off,
                    trace_dbm_off,
                ) = single_sweep(sa)
                save_spectrum_csv(os.path.join(pair_dir, "off_spectrum.csv"), freqs_off, trace_dbm_off)

                # Write CSV (order matches header)
                with open(CSV_PATH, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        pair_idx,
                        now_iso(),
                        on_marker_mw,
                        on_bg_median_mw,
                        on_window20k_net_mw,
                        on_window10k_net_mw,
                        on_window5k_net_mw,
                        on_window2k_net_mw,
                        on_window1k_net_mw,
                        now_iso(),
                        off_marker_mw,
                        off_bg_median_mw,
                        off_window20k_net_mw,
                        off_window10k_net_mw,
                        off_window5k_net_mw,
                        off_window2k_net_mw,
                        off_window1k_net_mw,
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


if __name__ == "__main__":
    main()
