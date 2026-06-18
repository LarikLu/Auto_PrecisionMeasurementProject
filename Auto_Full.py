# Larik Lu, Cundiff Lab
# Servo-blade ON/OFF + Spectrum Analyzer measurement
# Light ON/OFF is controlled by blade position, not by laser low/high power.
# June, 2026

import datetime as dt
import time
import csv
import os

import pyvisa
import serial
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -------------------- CONFIGURATION --------------------

# Instruments
LASER_ADDR = "TCPIP0::100.65.18.89::inst0::INSTR"
SA_ADDR    = "GPIB1::18::INSTR"

# Arduino servo
ARDUINO_PORT = "COM3"      # Change this to your Arduino COM port
ARDUINO_BAUD = 9600

BLADE_ON_ANGLE  = 30       # Light ON
BLADE_OFF_ANGLE = 50       # Light OFF
WAIT_AFTER_BLADE = 10.0     # seconds after blade movement

# Laser
LASER_POWER_W = 1e-3      # fixed laser power during the run
LASER_WAVELENGTH = 1550    # nm
WAIT_AFTER_LASER_POWER = 10.0

# Measurement
TOTAL_PAIRS = 10           # each pair = blade ON measurement + blade OFF measurement

# Spectrum analyzer
SA_CENTER  = "451.1MHz"
SA_SPAN    = "800Hz"
SA_RBW     = "10Hz"
SA_VBW     = "10Hz"
SA_SWT     = "AUTO"
SA_ATT     = "AUTO"
SA_REF     = "-70dBm"

# Signal / noise calculation
POWER_WINDOW1_HZ = 70      # marker center +- window/2
WINDOW1_OFFSET_HZ = 0
EDGE_BW_HZ = 50            # noise estimated from both trace edges

# Output
OPERATOR = "Larik Lu"

# -------------------------------------------------------


def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")


def mw_to_dbm(power_mw):
    if power_mw <= 0 or np.isnan(power_mw):
        return np.nan
    return 10 * np.log10(power_mw)


def dbm_to_mw(power_dbm):
    return 10 ** (power_dbm / 10.0)


def log_write(logf, msg):
    line = f"[{now_iso()}] {msg}"
    print(line)
    logf.write(line + "\n")
    logf.flush()


# -------------------- Arduino / Servo --------------------

def open_arduino(logf=None):
    arduino = serial.Serial(ARDUINO_PORT, ARDUINO_BAUD, timeout=2)

    # Arduino resets when serial port opens; wait for it to finish setup()
    time.sleep(2.0)

    # Clear any startup message like "READY"
    arduino.reset_input_buffer()

    if logf:
        log_write(logf, "Arduino connection opened")

    return arduino


def send_arduino_command(arduino, cmd, wait_s=0.2):
    arduino.write((cmd + "\n").encode())
    time.sleep(wait_s)
    response = arduino.readline().decode(errors="replace").strip()
    return response


def set_blade(arduino, state, logf=None):
    """
    state:
        "ON"  -> servo angle BLADE_ON_ANGLE, light passes
        "OFF" -> servo angle BLADE_OFF_ANGLE, light blocked
    """
    if state not in ["ON", "OFF"]:
        raise ValueError("state must be 'ON' or 'OFF'")

    response = send_arduino_command(arduino, state, wait_s=0.3)

    if logf:
        log_write(logf, f"Blade command {state}, Arduino response: {response}")

    if not response.startswith("OK"):
        raise RuntimeError(f"Arduino did not confirm command {state}. Response: {response}")

    time.sleep(WAIT_AFTER_BLADE)


# -------------------- Spectrum Analyzer --------------------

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
        sweep_time = float(sa.query(":SWE:TIME?"))
        sa.timeout = int(max(10000, sweep_time * 3000))
    except Exception:
        sa.timeout = 10000


def single_sweep(sa):
    """
    One spectrum-analyzer sweep.

    Returns:
        marker_amp_mw
        marker_amp_dbm
        noise_median_mw
        noise_median_dbm
        window_sum_mw
        window_sum_mw_sub
        freqs
        trace_dbm
    """

    sa.write("INIT:IMM")
    sa.query("*OPC?")

    marker_amp_dbm = float(sa.query(":CALC:MARK1:Y?"))
    marker_amp_mw = dbm_to_mw(marker_amp_dbm)

    marker_x_hz = float(sa.query(":CALC:MARK1:X?"))

    trace_str = sa.query(":TRAC? TRACE1")
    trace_dbm = np.fromstring(trace_str, sep=",")

    freq_start = float(sa.query(":FREQ:STAR?"))
    freq_stop = float(sa.query(":FREQ:STOP?"))

    num_points = len(trace_dbm)
    freqs = np.linspace(freq_start, freq_stop, num_points)

    # Noise/background from edge bands
    f_min = freqs[0]
    f_max = freqs[-1]

    edge_mask = (freqs <= (f_min + EDGE_BW_HZ)) | (freqs >= (f_max - EDGE_BW_HZ))
    edge_mw = dbm_to_mw(trace_dbm[edge_mask])

    noise_median_mw = float(np.median(edge_mw))
    noise_median_dbm = float(mw_to_dbm(noise_median_mw))

    # Signal window around marker
    half_window = POWER_WINDOW1_HZ / 2.0
    window_center_hz = marker_x_hz + WINDOW1_OFFSET_HZ

    window_mask = np.abs(freqs - window_center_hz) <= half_window
    window_trace_mw = dbm_to_mw(trace_dbm[window_mask])

    window_sum_mw = float(np.sum(window_trace_mw))
    n_points = int(window_trace_mw.size)

    window_sum_mw_sub = float(window_sum_mw - noise_median_mw * n_points)

    return (
        marker_amp_mw,
        marker_amp_dbm,
        noise_median_mw,
        noise_median_dbm,
        window_sum_mw,
        window_sum_mw_sub,
        freqs,
        trace_dbm,
    )


# -------------------- File Saving --------------------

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


def ensure_csv_header(path):
    new_file = not os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)

        if new_file:
            writer.writerow([
                "pair_index",

                "timestamp_blade_on",
                "blade_on_angle_deg",
                "blade_on_marker_mw",
                "blade_on_marker_dbm",
                "blade_on_noise_median_mw",
                "blade_on_noise_median_dbm",
                "blade_on_window_sum_mw",
                "blade_on_window_sum_mw_sub",

                "timestamp_blade_off",
                "blade_off_angle_deg",
                "blade_off_marker_mw",
                "blade_off_marker_dbm",
                "blade_off_noise_median_mw",
                "blade_off_noise_median_dbm",
                "blade_off_window_sum_mw",
                "blade_off_window_sum_mw_sub",

                "laser_power_W",
                "laser_wavelength_nm",
                "manual_edfa_pump_percent",
                "notes",
            ])


def save_spectrum_csv(path, freqs, trace_dbm):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["freq_Hz", "power_dBm", "power_mW"])

        for f_hz, p_dbm in zip(freqs, trace_dbm):
            writer.writerow([f_hz, p_dbm, dbm_to_mw(p_dbm)])


# -------------------- Plotting / Summary --------------------

def plot_signal_from_csv(csv_path, run_dir):
    """
    Plot blade ON/OFF amplitude data points and average lines.
    Here the signal metric is background-subtracted window sum.
    """

    df = pd.read_csv(csv_path)

    x = df["pair_index"].to_numpy()

    on_y = df["blade_on_window_sum_mw_sub"].to_numpy()
    off_y = df["blade_off_window_sum_mw_sub"].to_numpy()

    on_avg = np.nanmean(on_y)
    off_avg = np.nanmean(off_y)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(x, on_y, "o-", label="Blade ON data")
    ax.plot(x, off_y, "x-", label="Blade OFF data")

    ax.axhline(on_avg, linestyle="--", label=f"Blade ON average = {on_avg:.4e} mW")
    ax.axhline(off_avg, linestyle="--", label=f"Blade OFF average = {off_avg:.4e} mW")

    ax.set_title("Blade ON/OFF Amplitude with Averages")
    ax.set_xlabel("Pair Index")
    ax.set_ylabel("Background-subtracted window sum (mW)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plot_signal_on_off_with_average.png"), dpi=200)
    plt.close(fig)


def plot_noise_from_csv(csv_path, run_dir):
    """
    Plot noise separately from amplitude.
    Noise metric = median edge-band power in linear mW.
    No dBm conversion for average noise.
    """

    df = pd.read_csv(csv_path)

    x = df["pair_index"].to_numpy()

    on_noise_mw = df["blade_on_noise_median_mw"].to_numpy()
    off_noise_mw = df["blade_off_noise_median_mw"].to_numpy()

    on_noise_avg_mw = np.nanmean(on_noise_mw)
    off_noise_avg_mw = np.nanmean(off_noise_mw)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(x, on_noise_mw, "o-", label="Blade ON noise")
    ax.plot(x, off_noise_mw, "x-", label="Blade OFF noise")

    ax.axhline(on_noise_avg_mw, linestyle="--", label=f"ON avg noise = {on_noise_avg_mw:.4e} mW")
    ax.axhline(off_noise_avg_mw, linestyle="--", label=f"OFF avg noise = {off_noise_avg_mw:.4e} mW")

    ax.set_title("Blade ON/OFF Noise with Averages")
    ax.set_xlabel("Pair Index")
    ax.set_ylabel("Noise level, edge median (mW)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "plot_noise_on_off_with_average.png"), dpi=200)
    plt.close(fig)


def save_summary(csv_path, run_dir):
    df = pd.read_csv(csv_path)

    on_signal = df["blade_on_window_sum_mw_sub"].to_numpy()
    off_signal = df["blade_off_window_sum_mw_sub"].to_numpy()

    on_marker_mw = df["blade_on_marker_mw"].to_numpy()
    off_marker_mw = df["blade_off_marker_mw"].to_numpy()

    on_noise_mw = df["blade_on_noise_median_mw"].to_numpy()
    off_noise_mw = df["blade_off_noise_median_mw"].to_numpy()

    summary = {
        "num_pairs": len(df),

        "blade_on_signal_avg_mw": np.nanmean(on_signal),
        "blade_on_signal_std_mw": np.nanstd(on_signal, ddof=1) if len(on_signal) > 1 else np.nan,

        "blade_off_signal_avg_mw": np.nanmean(off_signal),
        "blade_off_signal_std_mw": np.nanstd(off_signal, ddof=1) if len(off_signal) > 1 else np.nan,

        "blade_on_marker_avg_mw": np.nanmean(on_marker_mw),
        "blade_off_marker_avg_mw": np.nanmean(off_marker_mw),

        "blade_on_noise_avg_mw": np.nanmean(on_noise_mw),
        "blade_on_noise_std_mw": np.nanstd(on_noise_mw, ddof=1) if len(on_noise_mw) > 1 else np.nan,

        "blade_off_noise_avg_mw": np.nanmean(off_noise_mw),
        "blade_off_noise_std_mw": np.nanstd(off_noise_mw, ddof=1) if len(off_noise_mw) > 1 else np.nan,
    }

    summary_path = os.path.join(run_dir, "summary_average_noise.csv")

    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])

        for k, v in summary.items():
            writer.writerow([k, v])

    txt_path = os.path.join(run_dir, "experiment_summary.txt")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Experiment Summary\n")
        f.write("==================\n\n")

        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    return summary_path, txt_path


# -------------------- Main Experiment --------------------

def main():
    print("\nManual metadata for this condition")
    print("----------------------------------")
    manual_edfa_pump_percent = input("Enter EDFA pump level manually, e.g. 50, 60, 70: ").strip()
    notes = input("Notes for this run, optional: ").strip()

    start_time = dt.datetime.now()
    date_str = start_time.strftime("%Y-%m-%d")

    base_dir = os.path.join("experiments", date_str)
    os.makedirs(base_dir, exist_ok=True)

    run_number = get_next_run_number(base_dir)
    run_dir = os.path.join(base_dir, f"run_{run_number:02d}")
    os.makedirs(run_dir, exist_ok=True)

    spectra_base_dir = os.path.join(run_dir, "spectra")
    os.makedirs(spectra_base_dir, exist_ok=True)

    csv_path = os.path.join(run_dir, f"blade_on_off_pairs_run_{run_number:02d}.csv")
    log_path = os.path.join(run_dir, f"experiment_log_run_{run_number:02d}.txt")

    rm = None
    laser = None
    sa = None
    arduino = None

    with open(log_path, "a", encoding="utf-8", errors="replace") as logf:
        log_write(logf, "Experiment started")
        log_write(logf, f"Operator: {OPERATOR}")
        log_write(logf, f"Run directory: {run_dir}")
        log_write(logf, f"Results CSV: {csv_path}")
        log_write(logf, f"Laser address: {LASER_ADDR}")
        log_write(logf, f"Spectrum Analyzer address: {SA_ADDR}")
        log_write(logf, f"Arduino port: {ARDUINO_PORT}")
        log_write(logf, f"Laser power fixed at {LASER_POWER_W} W")
        log_write(logf, f"Laser wavelength: {LASER_WAVELENGTH} nm")
        log_write(logf, f"Manual EDFA pump level: {manual_edfa_pump_percent}")
        log_write(logf, f"Blade ON angle: {BLADE_ON_ANGLE} deg")
        log_write(logf, f"Blade OFF angle: {BLADE_OFF_ANGLE} deg")
        log_write(logf, f"Total pairs: {TOTAL_PAIRS}")
        log_write(logf, f"SA parameters: Center={SA_CENTER}, Span={SA_SPAN}, RBW={SA_RBW}, VBW={SA_VBW}, Ref={SA_REF}")
        log_write(logf, f"Noise edge bandwidth: {EDGE_BW_HZ} Hz")
        log_write(logf, f"Signal window: ±{POWER_WINDOW1_HZ / 2.0} Hz around marker")
        log_write(logf, f"Notes: {notes}")
        log_write(logf, "------------------------------------------------------------")

        try:
            rm = pyvisa.ResourceManager()

            laser = rm.open_resource(LASER_ADDR)
            sa = rm.open_resource(SA_ADDR)

            arduino = open_arduino(logf)

            setup_spectrum_analyzer(sa)
            ensure_csv_header(csv_path)

            # Set laser power once.
            # ON/OFF is now controlled by blade, not by laser power.
            log_write(logf, "Setting laser wavelength and fixed power")
            laser.write(f":SOUR0:WAV {LASER_WAVELENGTH}NM")
            laser.write("sour0:pow:stat 1")
            laser.write(f":SOUR0:POW:LEV {LASER_POWER_W}")

            log_write(logf, f"Waiting {WAIT_AFTER_LASER_POWER} s after setting laser power")
            time.sleep(WAIT_AFTER_LASER_POWER)

            # Start from blade OFF
            log_write(logf, "Setting blade to OFF before measurement")
            set_blade(arduino, "OFF", logf)

            for pair_idx in range(1, TOTAL_PAIRS + 1):
                log_write(logf, f"Starting pair {pair_idx}/{TOTAL_PAIRS}")

                pair_dir = os.path.join(spectra_base_dir, f"pair_{pair_idx:03d}")
                os.makedirs(pair_dir, exist_ok=True)

                # -------------------- Blade ON measurement --------------------
                set_blade(arduino, "ON", logf)
                timestamp_on = now_iso()

                (
                    on_marker_amp_mw,
                    on_marker_amp_dbm,
                    on_noise_median_mw,
                    on_noise_median_dbm,
                    on_window_sum_mw,
                    on_window_sum_mw_sub,
                    freqs_on,
                    trace_dbm_on,
                ) = single_sweep(sa)

                save_spectrum_csv(
                    os.path.join(pair_dir, "blade_on_spectrum.csv"),
                    freqs_on,
                    trace_dbm_on
                )

                log_write(
                    logf,
                    f"Pair {pair_idx} ON: marker={on_marker_amp_dbm:.2f} dBm, "
                    f"noise={on_noise_median_dbm:.2f} dBm, "
                    f"window_sub={on_window_sum_mw_sub:.4e} mW"
                )

                # -------------------- Blade OFF measurement --------------------
                set_blade(arduino, "OFF", logf)
                timestamp_off = now_iso()

                (
                    off_marker_amp_mw,
                    off_marker_amp_dbm,
                    off_noise_median_mw,
                    off_noise_median_dbm,
                    off_window_sum_mw,
                    off_window_sum_mw_sub,
                    freqs_off,
                    trace_dbm_off,
                ) = single_sweep(sa)

                save_spectrum_csv(
                    os.path.join(pair_dir, "blade_off_spectrum.csv"),
                    freqs_off,
                    trace_dbm_off
                )

                log_write(
                    logf,
                    f"Pair {pair_idx} OFF: marker={off_marker_amp_dbm:.2f} dBm, "
                    f"noise={off_noise_median_dbm:.2f} dBm, "
                    f"window_sub={off_window_sum_mw_sub:.4e} mW"
                )

                # -------------------- Write pair row --------------------
                with open(csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        pair_idx,

                        timestamp_on,
                        BLADE_ON_ANGLE,
                        on_marker_amp_mw,
                        on_marker_amp_dbm,
                        on_noise_median_mw,
                        on_noise_median_dbm,
                        on_window_sum_mw,
                        on_window_sum_mw_sub,

                        timestamp_off,
                        BLADE_OFF_ANGLE,
                        off_marker_amp_mw,
                        off_marker_amp_dbm,
                        off_noise_median_mw,
                        off_noise_median_dbm,
                        off_window_sum_mw,
                        off_window_sum_mw_sub,

                        LASER_POWER_W,
                        LASER_WAVELENGTH,
                        manual_edfa_pump_percent,
                        notes,
                    ])

                log_write(logf, f"Finished pair {pair_idx}/{TOTAL_PAIRS}")
                log_write(logf, "------------------------------------------------------------")

            # End from blade OFF
            log_write(logf, "Measurement loop finished. Setting blade to OFF.")
            set_blade(arduino, "OFF", logf)

            log_write(logf, "Creating plots and summary files")
            plot_signal_from_csv(csv_path, run_dir)
            plot_noise_from_csv(csv_path, run_dir)
            summary_csv, summary_txt = save_summary(csv_path, run_dir)

            log_write(logf, f"Saved signal plot: {os.path.join(run_dir, 'plot_signal_on_off_with_average.png')}")
            log_write(logf, f"Saved noise plot: {os.path.join(run_dir, 'plot_noise_on_off_with_average.png')}")
            log_write(logf, f"Saved summary CSV: {summary_csv}")
            log_write(logf, f"Saved summary TXT: {summary_txt}")

            log_write(logf, "Experiment completed successfully")

        except KeyboardInterrupt:
            log_write(logf, "Experiment manually stopped by KeyboardInterrupt")

        except Exception as e:
            log_write(logf, f"ERROR: {repr(e)}")
            raise

        finally:
            try:
                if arduino is not None:
                    try:
                        set_blade(arduino, "OFF", logf)
                    except Exception:
                        pass
                    arduino.close()
                    log_write(logf, "Arduino connection closed")
            except Exception:
                pass

            try:
                if laser is not None:
                    # Safety: turn laser output off at the end
                    laser.write("sour0:pow:stat 0")
                    laser.close()
                    log_write(logf, "Laser output disabled and connection closed")
            except Exception:
                pass

            try:
                if sa is not None:
                    sa.close()
                    log_write(logf, "Spectrum analyzer connection closed")
            except Exception:
                pass

            try:
                if rm is not None:
                    rm.close()
            except Exception:
                pass

            log_write(logf, f"End time: {now_iso()}")

    return run_dir, csv_path


if __name__ == "__main__":
    run_dir, csv_path = main()
    print("\nDone.")
    print("Run directory:", run_dir)
    print("Main CSV:", csv_path)