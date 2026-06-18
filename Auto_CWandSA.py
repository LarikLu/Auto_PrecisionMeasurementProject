# Name: Larik Lu, Cundiff Lab
# Date: November 2nd, 2025.

import datetime as dt
import time
import csv
import os
import pyvisa
import numpy as np

# -------------------- CONFIGURATION --------------------
LASER_ADDR = "TCPIP0::100.65.18.89::inst0::INSTR"
SA_ADDR    = "GPIB0::18::INSTR"

LASER_LOW_W  = 1e-3        # 1 mW (OFF)
LASER_HIGH_W = 16e-3       # 16 mW (ON)
LASER_WAVELENGTH = 1550    # nm
WAIT_AFTER_POWER = 4.0     # seconds after power change
TOTAL_SWITCHES = 100       # total ON/OFF toggles = 50 ON/OFF pairs

SA_CENTER  = "1002.2MHz"
SA_SPAN    = "50kHz"
SA_RBW     = "10Hz"
SA_VBW     = "10Hz"
SA_SWT     = "AUTO"
SA_ATT     = "AUTO"
SA_REF     = "-70dBm"
# -------------------------------------------------------

def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")

def log_write(logf, msg):
    """Write message to both console and log file."""
    line = f"[{now_iso()}] {msg}"
    print(line)
    logf.write(line + "\n")
    logf.flush()

def setup_spectrum_analyzer(sa):
    """Configure spectrum analyzer with given parameters."""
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

def single_sweep(sa):
    """Run one sweep and return (marker_amp_mw, subtracted_mw), excluding the marker point from background averaging."""
    sa.write("INIT:IMM")
    sa.query("*OPC?")  # wait until sweep completes

    # read marker amplitude
    marker_amp_dbm = float(sa.query(":CALC:MARK1:Y?"))
    marker_amp_mw = 10 ** (marker_amp_dbm / 10)
    marker_x_hz = float(sa.query(":CALC:MARK1:X?"))  # marker frequency position (for finding closest point)

    # get trace
    trace_str = sa.query(":TRAC? TRACE1")
    trace_dbm = np.fromstring(trace_str, sep=",")

    # get frequency axis (so we can find the marker index)
    freq_start = float(sa.query(":FREQ:STAR?"))
    freq_stop = float(sa.query(":FREQ:STOP?"))
    num_points = len(trace_dbm)
    freqs = np.linspace(freq_start, freq_stop, num_points)

    # find the index closest to the marker frequency
    idx_marker = (np.abs(freqs - marker_x_hz)).argmin()

    # remove the marker point from averaging
    trace_dbm_wo_marker = np.delete(trace_dbm, idx_marker)

    # average in linear scale
    trace_mw = 10 ** (trace_dbm_wo_marker / 10.0)
    avg_mw = np.mean(trace_mw)

    subtracted_mw = marker_amp_mw - avg_mw
    return marker_amp_mw, subtracted_mw

def ensure_csv_header(path):
    """Create CSV header if not exists."""
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow([
                "pair_index",
                "timestamp_on",  "on_marker_mw",  "on_subtracted_mw",
                "timestamp_off", "off_marker_mw", "off_subtracted_mw"
            ])

def get_next_run_number(base_dir):
    """Determine next available run number."""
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

def main():
    start_time = dt.datetime.now()
    date_str = start_time.strftime("%Y-%m-%d")

    # --- Create date and run folder ---
    base_dir = os.path.join("experiments", date_str)
    os.makedirs(base_dir, exist_ok=True)

    run_number = get_next_run_number(base_dir)
    run_dir = os.path.join(base_dir, f"run_{run_number:02d}")
    os.makedirs(run_dir, exist_ok=True)

    CSV_PATH = os.path.join(run_dir, f"sa_on_off_pairs_run_{run_number:02d}.csv")
    LOG_PATH = os.path.join(run_dir, f"experiment_log_run_{run_number:02d}.txt")

    rm = pyvisa.ResourceManager()
    laser = rm.open_resource(LASER_ADDR)
    sa = rm.open_resource(SA_ADDR)

    laser.write(f":SOUR0:WAV {LASER_WAVELENGTH}NM")

    with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as logf:
        log_write(logf, f"Experiment started | Operator: Larik Lu")
        log_write(logf, f"Date folder: {base_dir}")
        log_write(logf, f"Run number: {run_number:02d}")
        log_write(logf, f"Laser address: {LASER_ADDR}")
        log_write(logf, f"Spectrum Analyzer address: {SA_ADDR}")
        log_write(logf, f"SA parameters: Center={SA_CENTER}, Span={SA_SPAN}, RBW={SA_RBW}, VBW={SA_VBW}, Ref={SA_REF}")
        log_write(logf, f"Laser settings: Low={LASER_LOW_W:f} W, High={LASER_HIGH_W:f} W")
        log_write(logf, f"Wait after power change: {WAIT_AFTER_POWER}s, Total switches: {TOTAL_SWITCHES}")
        log_write(logf, f"Results CSV: {CSV_PATH}")
        log_write(logf, "------------------------------------------------------------")

        try:
            # Connect instruments
            laser = rm.open_resource(LASER_ADDR, timeout=5000)
            sa    = rm.open_resource(SA_ADDR)
            log_write(logf, "Connected to instruments successfully.")
            setup_spectrum_analyzer(sa)
            ensure_csv_header(CSV_PATH)
            pairs = TOTAL_SWITCHES // 2

            for pair_idx in range(1, pairs + 1):
                # -------- ON measurement --------
                laser.write(f":SOUR0:POW:LEV {LASER_HIGH_W}")
                time.sleep(WAIT_AFTER_POWER)
                on_marker_mw, on_sub_mw = single_sweep(sa)

                # -------- OFF measurement --------
                laser.write(f":SOUR0:POW:LEV {LASER_LOW_W}")
                time.sleep(WAIT_AFTER_POWER)
                off_marker_mw, off_sub_mw = single_sweep(sa)

                # -------- Save to CSV --------
                with open(CSV_PATH, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        pair_idx,
                        now_iso(), on_marker_mw, on_sub_mw,
                        now_iso(), off_marker_mw, off_sub_mw
                    ])

            log_write(logf, f"Experiment completed successfully, {pairs} ON/OFF pairs collected.")

        except KeyboardInterrupt:
            log_write(logf, "Experiment manually stopped by user.")
        except Exception as e:
            log_write(logf, f"ERROR occurred: {repr(e)}")
        finally:
            # Always return laser to low power and close connections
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
            log_write(logf, f"Connections closed. Experiment end time: {now_iso()}")
            log_write(logf, "============================================================\n")

if __name__ == "__main__":
    main()