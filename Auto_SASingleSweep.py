# Name: Larik Lu, Cundiff Lab
# Date: November 2nd, 2025.
# Function: Setup sweeping parameters, perform one sweep, and return marker intensity before and after background subtraction.

import datetime as dt
import pyvisa
import numpy as np

LASER_ADDR = "TCPIP0::100.65.18.89::inst0::INSTR"  # laser address
SA_ADDR    = "GPIB1::18::INSTR"                    # spectrum analyzer address

rm = pyvisa.ResourceManager()
laser = rm.open_resource(LASER_ADDR)
laser.timeout = 5000
sa = rm.open_resource(SA_ADDR)

LASER_POWER_UNIT_CMD = ":SOUR0:POW:UNIT W"  # keep Watts to match values
LASER_LOW_W  = 1e-3      # 1 mW  (OFF / background)
LASER_HIGH_W = 16e-3     # 16 mW (ON  / peak)

ITERATIONS = 100
SETTLE_S   = 0.3         # wait after changing laser power

SA_CENTER  = "20MHz"
SA_SPAN    = "50kHz"
SA_RBW     = "10Hz"
SA_VBW     = "10Hz"
SA_SWT     = "AUTO"
SA_ATT     = "AUTO"
SA_REF     = "-70dBm"
SA_MARKER  = SA_CENTER

CSV_PATH = "sa_peaks.csv"
AVG_PLOT_PNG = "on_off_averaged_plot.png"

def now_iso():
    return dt.datetime.now().isoformat(timespec="seconds")

sa.write("UNIT:POW DBM")
sa.write(":SYST:PRES")
sa.write(f":FREQ:CENT {SA_CENTER}")
sa.write(f"FREQ:SPAN {SA_SPAN}")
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

sa.timeout = int(float(sa.query(":SWE:TIME?"))*2000)

sa.write("INIT:IMM")
sa.query("*OPC?")

marker_amp = float(sa.query(":CALC:MARK1:Y?"))

trace_str = sa.query(":TRAC? TRACE1")
trace_dbm = np.fromstring(trace_str, sep=",")
trace_mw = 10 ** (trace_dbm / 10.0)
background_avg_mw = np.mean(trace_mw)
background_avg_dbm = 10 * np.log10(background_avg_mw)

marker_diff_db = marker_amp - background_avg_dbm

print("The peak is: ", marker_amp, "dBm")
print("After background subtraction: ", marker_diff_db, "dBm")
