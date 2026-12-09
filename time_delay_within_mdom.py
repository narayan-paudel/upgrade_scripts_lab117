

import os
from pathlib import Path
import re
import shutil
import time
from time import time_ns
import threading
import math
import random
import sys

import logging

from RapCal import rapcal
import fh_icm_api.cli.icm_command_script as ics
from fh_icm_api.icmnet import ICMNet
from fh_icm_api.icmregs import GPS_CTRL


from boardtype import getBoardName

import numpy as np
from datetime import datetime, timezone

from typing import Any

import pickle as pkl


# DEFAULT_DISC_THRESHOLD = 0.003 #worked
DEFAULT_DISC_THRESHOLD = 0.02 #Jim suggested Jun 5 2026, also worked for dim light, laser 0.002 bright direct light 0.02
DEFAULT_DEGG_FPGA_IMAGE = 'degg_fpga.gz'
DEFAULT_MDOM_FPGA_IMAGE = 'mdom_fpga.gz'

DEFAULT_FIR_THRESHOLD = 13000 #for dim indirect light 1300 , for very bright direct light 13000
DEFAULT_FIR_COEFFICIENTS = [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 4, 2, 0, 0, 0, ]

DEFAULT_BRIGHTNESS = 30000 #range 0-65535, for brighter than SPE (27000) 30000
DEFAULT_CAL_FREQ = 10 #Hz to be safe, previously working with 3000 Hz between modules

DEFAULT_MDOM_TRIG_MASK = 0xFFFFFF


import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--host",dest="HOST", default="fieldhub01", type=str, required=False,help="localhost")
parser.add_argument("-p","--port", dest="CTRL_PORT",default=6040, type=int, help="control port")
parser.add_argument("-w","--device", dest="DEVICE",default=2,type=int, help="Upgrade device 1 in PSL setup",)
parser.add_argument("-c","--calibrate", dest="CALIBRATE",action='store_true',default=False, help="calibrate the HV, baseline from flash")
parser.add_argument("--buffer", dest="BUFFER",action='store_true', help="Use hit buffer for waveform readout")
parser.add_argument("--disc_threshold", dest="DISC_THRESHOLD",default=DEFAULT_DISC_THRESHOLD, type=float, help="discriminator threshold")
parser.add_argument("--mdom_trig_mask", dest="MDOM_TRIG_MASK",default=DEFAULT_MDOM_TRIG_MASK, help="mDOM trigger mask")
parser.add_argument("--mdom_fpga_image", dest="MDOM_FPGA_IMAGE",default=DEFAULT_MDOM_FPGA_IMAGE, type=str, help="mDOM FPGA image")
parser.add_argument("--fir_threshold", dest="FIR_THRESHOLD",default=DEFAULT_FIR_THRESHOLD, type=int, help="FIR threshold")
parser.add_argument("--fir_coefficients", dest="FIR_COEFFICIENTS",default=DEFAULT_FIR_COEFFICIENTS, nargs='+', type=int, help="FIR coefficients")
parser.add_argument("-degg_channels","--degg_channels", dest="DEGG_CHANNELS",default=[0,1], nargs='+', type=int, help="DEGG channels to use")
parser.add_argument("-degg_fpga_image","--degg_fpga_image", dest="DEGG_FPGA_IMAGE",default=DEFAULT_DEGG_FPGA_IMAGE, type=str, help="DEGG FPGA image")
parser.add_argument("-l","--light", dest="LIGHT",default="laser", type=str, help="light source laser,flasher,Dark")
parser.add_argument("--chain", dest="CHAIN",default="1", type=str, help="which led chain to flash 1,2,or both")
parser.add_argument("-led","--led", dest="LED",default="3", type=str, help="which led to flash 1,2,3,4,5,all")
parser.add_argument("-f","--cal_freq", dest="CAL_FREQ",default=DEFAULT_CAL_FREQ, type=float, help="calibration frequency")
parser.add_argument("-npulse","--npulse", dest="NPULSE",default=0, type=int, help="no of calibration pulses")
parser.add_argument("--flasher_duration", dest="FLASHER_DURATION",default=0, type=int, help="flasher duration in s")
parser.add_argument("-b","--bias_dac", dest="BRIGHTNESS",default=DEFAULT_BRIGHTNESS, type=int, help="LED brightness DAC 0-60000 SPE 27000")
parser.add_argument("-t","--duration", dest="DURATION",default=10, type=int, help="run duration in seconds")
parser.add_argument("--check_offset", dest="CHECK_OFFSET",action='store_true',default=False,help="offset to check in nanoseconds")
parser.add_argument("-o","--outfilelabel", dest="OUTFILE",default='rapcaldata_laser_off',type=str, help="suffix of file name with delay measurements")
parser.add_argument("-dataDir","--data_folder", dest="DATA_FOLDER",default='/home/verical/flasher-ops/laser-data/',type=str, help="folder to save the data")
parser.add_argument("-s","--savefile", dest="SAVEFILE",action='store_true',default=False, help="flag to save output file")
parser.add_argument("-format","--outfileformat", dest="OUTFILEFORMAT",default='json', help="format of the output file (json, pkl)")
parser.add_argument("-check_scalar_rate","--check_scalar_rate", dest="CHECK_SCALAR_RATE",action='store_true',default=False, help="flag to check scalar rate")
parser.add_argument("-r","--run_number", dest="RUN_NUMBER",default=0, help="run number for the measurement")
# parser.add_argument("-r","--run_number", dest="RUN_NUMBER",default=0, help="run number for the measurement")
args = parser.parse_args()

print(args)



CTRL_PORT = args.CTRL_PORT
HOST = args.HOST
DEVICE = args.DEVICE
RUN_DURATION = args.DURATION
MAX_RUNS = 10000
OUTFILE = args.OUTFILE
DATA_FOLDER = args.DATA_FOLDER
LIGHT = args.LIGHT
SAVEFILE = args.SAVEFILE
# COINCIDENCE_WINDOW = args.COINCIDENCE_WINDOW
BUFFER = args.BUFFER
DISC_THRESHOLD = args.DISC_THRESHOLD
MDOM_FPGA_IMAGE = args.MDOM_FPGA_IMAGE
FIR_THRESHOLD = args.FIR_THRESHOLD
FIR_COEFFICIENTS = args.FIR_COEFFICIENTS
DEGG_CHANNELS = args.DEGG_CHANNELS
DEGG_FPGA_IMAGE = args.DEGG_FPGA_IMAGE
CHECK_SCALAR_RATE = args.CHECK_SCALAR_RATE
MDOM_TRIG_MASK = args.MDOM_TRIG_MASK




PORT = CTRL_PORT - 1000 + DEVICE

# GPS ready polling times
POLL_MAX = 1.25
POLL_INTERVAL = 0.25

RESET_HOLD_SECONDS = 2.0
POST_RESET_DELAY_SECONDS = 2.0

SESSION_RETRY_TIMEOUT_SECONDS = 20.0
SESSION_RETRY_INTERVAL_SECONDS = 1.0

RAPCAL_HEADER_BYTES = 4


DEGG_HV_SETTLE_TOLERANCE_VOLTS = 30.0
DEGG_HV_SETTLE_TIMEOUT_SECONDS = 35.0
DEGG_HV_SETTLE_POLL_INTERVAL_SECONDS = 2.0
DEGG_NUM_CHANNELS = 2
DEGG_FLASH_HV_PATTERN = re.compile(r"Channel:\s*(\d+)\s+HV:\s*([-+]?\d+(?:\.\d+)?)")
DEGG_SCALER_PERIOD_US = 1_000_000
DEGG_SCALER_DEADTIME_CYCLES = 240


PDOM_HV_SETTLE_TOLERANCE_VOLTS = 30.0
PDOM_HV_SETTLE_TIMEOUT_SECONDS = 35.0
PDOM_HV_SETTLE_POLL_INTERVAL_SECONDS = 2.0
PDOM_NUM_CHANNELS = 1
PDOM_FLASH_HV_PATTERN = re.compile(r"Channel:\s*(\d+)\s+HV:\s*([-+]?\d+(?:\.\d+)?)")
PDOM_SCALER_PERIOD_US = 1_000_000
PDOM_SCALER_DEADTIME_CYCLES = 240

MDOM_HV_SETTLE_TOLERANCE_VOLTS = 1.0
MDOM_HV_SETTLE_TIMEOUT_SECONDS = 30.0
MDOM_HV_SETTLE_POLL_INTERVAL_SECONDS = 1.0
MDOM_NUM_CHANNELS = 24
MDOM_FLASH_HV_PATTERN = re.compile(r"Channel:\s*(\d+)\s+HV:\s*([-+]?\d+(?:\.\d+)?)")
MDOM_SCALER_PERIOD_US = 1_000_000
MDOM_SCALER_DEADTIME_CYCLES = 120

CHECK_SCALAR_RATE = args.CHECK_SCALAR_RATE

CALIBRATE = args.CALIBRATE

duration = args.FLASHER_DURATION
use_hit_buffer = True
CAL_FREQ = args.CAL_FREQ
NPULSE = args.NPULSE
LED = args.LED
CHAIN = args.CHAIN
BRIGHTNESS = args.BRIGHTNESS

MDOM_ADC_RATE_MHZ = 120
MDOM_ADC_RATE_HZ = 120 * 1E6
MDOM_ADC_RATE_GHZ = 120 * 1E-3

MDOM_DISC_RATE_MHZ = MDOM_ADC_RATE_MHZ * 8
PRECISE_TIME_TO_NS = 1000. / MDOM_DISC_RATE_MHZ
PRECISE_TIME_TO_US = 1. / MDOM_DISC_RATE_MHZ
PRECISE_TIME_TO_S = 1e-6 / MDOM_DISC_RATE_MHZ
ADC_SAMPLE_TIME_TO_NS = 1000. / MDOM_ADC_RATE_MHZ
ADC_SAMPLE_TIME_TO_S = ADC_SAMPLE_TIME_TO_NS * 1E-9

ADC_V_PER_CNT = 2.0 / 4096
MDOM_FRONT_END_AMP_GAIN = 11.12
MDOM_FRONT_END_IMPEDANCE = 75
MDOM_CNT_TO_V_FACTOR = (ADC_V_PER_CNT / MDOM_FRONT_END_AMP_GAIN)
MDOM_CNT_TO_I_FACTOR = (MDOM_CNT_TO_V_FACTOR / MDOM_FRONT_END_IMPEDANCE)
MDOM_CNT_TO_PC_FACTOR = 1e12 * (MDOM_CNT_TO_I_FACTOR / MDOM_ADC_RATE_HZ)

SPE_LEVEL_DEFAULT = 26000
HV_DEFAULT = 90
DISC_DEFAULT_IN_MV = 0.004
DEFAULT_SPE_LEVEL_LASER = 900

N_CHANNELS = 24

ICM_CLOCK_FREQ = 60e6  # 60MHz
CAL_PULSE_PERIOD = 17.0666667e-6  # cal pulser period in seconds (17us)

print(f"Devices {HOST}:{PORT}:{DEVICE}")

argv_backup = sys.argv.copy()
print(f"sys {argv_backup}")
sys.argv = [sys.argv[0]]


# setup logger
logger = logging.getLogger('laser_logger')
logger.setLevel(logging.INFO)

# convert to UTC time
logging.Formatter.converter = time.gmtime

# define log format
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

##########
##########
epoch_ns_start = time_ns()
dt_start = datetime.fromtimestamp(epoch_ns_start/1e9, tz=timezone.utc)
# log_folder = f"/home/verical/flasher-ops/laser-data/NTS-test/{dt_start.strftime('%Y%m%d')}/logs/"

# data_folder = "/home/verical/flasher-ops/laser-data/"
# time_string = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
time_string = datetime.now(timezone.utc).strftime('%Y%m%d')
if not args.RUN_NUMBER:
    # time_string = ""
    data_folder = DATA_FOLDER + f"{time_string}/"
data_folder = DATA_FOLDER + f"{args.RUN_NUMBER}/"
if not os.path.exists(data_folder):
    os.makedirs(data_folder)

log_filename = f'{OUTFILE}_{dt_start.strftime("%Y%m%d_%H%M%S")}_{HOST}_{PORT}_{DEVICE}.log'
logfile = os.path.join(data_folder,log_filename)
logfile = Path(logfile)
#file handler
file_handler = logging.FileHandler(logfile)  
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
# Console Handler 
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def _require_ok(reply: dict[str, Any], action: str) -> Any:
    status = reply.get("status")
    if status != "OK":
        raise RuntimeError(f"{action} failed: {status}")
    return reply.get("value")

def _reset_mcu(host: str, wp_ctrl_port: int, wp_device_addr: int) -> None:
    from fh_icm_api.icmnet import ICMNet

    # logger.info(
    #     f"Asserting MCU reset via FieldHub host={host} "
    #     f"wp_ctrl_port={wp_ctrl_port} wp_device_addr={wp_device_addr}"
    # )
    with ICMNet(wp_ctrl_port, host=host) as icms:
        connected = _require_ok(icms.request("devlist"), "read connected device list")
        if wp_device_addr not in connected:
            raise RuntimeError(
                f"device {wp_device_addr} is not connected on {host}:{wp_ctrl_port}; "
                f"connected={connected}"
            )

        _require_ok(
            icms.request(f"mcu_reset {wp_device_addr}"),
            f"assert MCU reset on {wp_device_addr}",
        )
        time.sleep(RESET_HOLD_SECONDS)
        _require_ok(
            icms.request(f"mcu_reset_n {wp_device_addr}"),
            f"release MCU reset on {wp_device_addr}",
        )

    time.sleep(POST_RESET_DELAY_SECONDS)

def _set_pmt_hv_interlock(
    host: str, wp_ctrl_port: int, wp_device_addr: int, enabled: bool
) -> None:
    from fh_icm_api.icmnet import ICMNet

    command = "pmt_hv_enable" if enabled else "pmt_hv_disable"
    action = "Enabling" if enabled else "Disabling"
    # logger.info(
    #     f"{action} PMT HV interlock via FieldHub host={host} "
    #     f"wp_ctrl_port={wp_ctrl_port} wp_device_addr={wp_device_addr}"
    # )
    with ICMNet(wp_ctrl_port, host=host) as icms:
        connected = _require_ok(icms.request("devlist"), "read connected device list")
        if wp_device_addr not in connected:
            raise RuntimeError(
                f"device {wp_device_addr} is not connected on {host}:{wp_ctrl_port}; "
                f"connected={connected}"
            )
        _require_ok(
            icms.request(f"{command} {wp_device_addr}"),
            f"{command} on {wp_device_addr}",
        )


def _set_mcu_flash_interlock(
    host: str, wp_ctrl_port: int, wp_device_addr: int, enabled: bool
) -> None:
    from fh_icm_api.icmnet import ICMNet

    command = "mcu_flash_enable" if enabled else "mcu_flash_disable"
    action = "Enabling" if enabled else "Disabling"
    # logger.info(
    #     f"{action} PMT HV interlock via FieldHub host={host} "
    #     f"wp_ctrl_port={wp_ctrl_port} wp_device_addr={wp_device_addr}"
    # )
    with ICMNet(wp_ctrl_port, host=host) as icms:
        connected = _require_ok(icms.request("devlist"), "read connected device list")
        if wp_device_addr not in connected:
            raise RuntimeError(
                f"device {wp_device_addr} is not connected on {host}:{wp_ctrl_port}; "
                f"connected={connected}"
            )
        _require_ok(
            icms.request(f"{command} {wp_device_addr}"),
            f"{command} on {wp_device_addr}",
        )


def _set_lid_interlock(
    host: str, wp_ctrl_port: int, wp_device_addr: int, enabled: bool
) -> None:
    from fh_icm_api.icmnet import ICMNet

    command = "lid_enable" if enabled else "lid_disable"
    action = "Enabling" if enabled else "Disabling"
    # logger.info(
    #     f"{action} LID interlock via FieldHub host={host} "
    #     f"wp_ctrl_port={wp_ctrl_port} wp_device_addr={wp_device_addr}"
    # )
    with ICMNet(wp_ctrl_port, host=host) as icms:
        connected = _require_ok(icms.request("devlist"), "read connected device list")
        if wp_device_addr not in connected:
            raise RuntimeError(
                f"device {wp_device_addr} is not connected on {host}:{wp_ctrl_port}; "
                f"connected={connected}"
            )
        _require_ok(
            icms.request(f"{command} {wp_device_addr}"),
            f"{command} on {wp_device_addr}",
        )

for host, port, device in [
    (HOST, CTRL_PORT, DEVICE)
]:
    _reset_mcu(host, port, device)
    _set_pmt_hv_interlock(host, port, device, enabled=True)
    _set_mcu_flash_interlock(host, port, device, enabled=True)
    _set_lid_interlock(host, port, device, enabled=True)



def _read_flash_hv_targets_mdom(session) -> dict[int, float]:
    output = session.cmd("printFlashHV")
    matches = MDOM_FLASH_HV_PATTERN.findall(output)
    if len(matches) != MDOM_NUM_CHANNELS:
        raise RuntimeError(f"Expected {MDOM_NUM_CHANNELS} flash HV entries, got {len(matches)}")
    return {int(channel): float(voltage) for channel, voltage in matches}



def _wait_for_hv_targets_mdom(session, target_voltages: dict[int, float]) -> None:
    logger.info(
        f"Waiting for {len(target_voltages)} channel voltages to reach within "
        f"{MDOM_HV_SETTLE_TOLERANCE_VOLTS:.1f} V of target"
    )
    deadline = time.monotonic() + MDOM_HV_SETTLE_TIMEOUT_SECONDS

    while True:
        pending = []
        for channel, target in target_voltages.items():
            try:
                measured = session.mDOMUBaseGetMonitorVoltage(channel)
            except Exception as exc:
                pending.append(f"ch{channel:02d}=unavailable({exc})")
                continue

            if abs(measured - target) > MDOM_HV_SETTLE_TOLERANCE_VOLTS:
                pending.append(f"ch{channel:02d}={measured:.2f}/{target:.2f}V")

        if not pending:
            logger.info("All active PMT HV channels are within tolerance")
            return

        if time.monotonic() >= deadline:
            raise RuntimeError(
                "timed out waiting for PMT HV channels to settle: "
                + ", ".join(pending)
            )

        logger.info("Waiting on HV channels: " + ", ".join(pending))
        time.sleep(MDOM_HV_SETTLE_POLL_INTERVAL_SECONDS)

def _read_flash_hv_targets(session) -> dict[int, float]:
    print(getBoardName(session.getBoardType()))
    print(getBoardName(session.getBoardType()) == "pDOM")
    if getBoardName(session.getBoardType()) == "DEgg":
        NUM_CHANNELS = DEGG_NUM_CHANNELS
        FLASH_HV_PATTERN = DEGG_FLASH_HV_PATTERN
    elif getBoardName(session.getBoardType()) == "pDOM":
        NUM_CHANNELS = PDOM_NUM_CHANNELS
        FLASH_HV_PATTERN = PDOM_FLASH_HV_PATTERN
    elif getBoardName(session.getBoardType()) == "mDOM":
        NUM_CHANNELS = MDOM_NUM_CHANNELS
        FLASH_HV_PATTERN = MDOM_FLASH_HV_PATTERN
    else:
        raise RuntimeError(f"Unsupported board type: {getBoardName(session.getBoardType())}")
    output = session.cmd("printFlashHV")
    if getBoardName(session.getBoardType()) == "DEgg":
        matches = FLASH_HV_PATTERN.findall(output)[:2]
    elif getBoardName(session.getBoardType()) == "pDOM":
        matches = FLASH_HV_PATTERN.findall(output)[:1]

    # matches = FLASH_HV_PATTERN.findall(output)[:2]
    if len(matches) != NUM_CHANNELS:
        raise RuntimeError(f"Expected {NUM_CHANNELS} flash HV entries, got {len(matches)}")
    return {int(channel): float(voltage) for channel, voltage in matches}


def _wait_for_hv_targets(session, target_voltages: dict[int, float]) -> None:
    if getBoardName(session.getBoardType()) == "DEgg":
        HV_SETTLE_TOLERANCE_VOLTS = DEGG_HV_SETTLE_TOLERANCE_VOLTS
        HV_SETTLE_TIMEOUT_SECONDS = DEGG_HV_SETTLE_TIMEOUT_SECONDS
        HV_SETTLE_POLL_INTERVAL_SECONDS = DEGG_HV_SETTLE_POLL_INTERVAL_SECONDS
    elif getBoardName(session.getBoardType()) == "pDOM":
        HV_SETTLE_TOLERANCE_VOLTS = PDOM_HV_SETTLE_TOLERANCE_VOLTS
        HV_SETTLE_TIMEOUT_SECONDS = PDOM_HV_SETTLE_TIMEOUT_SECONDS
        HV_SETTLE_POLL_INTERVAL_SECONDS = PDOM_HV_SETTLE_POLL_INTERVAL_SECONDS
    elif getBoardName(session.getBoardType()) == "mDOM":
        HV_SETTLE_TOLERANCE_VOLTS = MDOM_HV_SETTLE_TOLERANCE_VOLTS
        HV_SETTLE_TIMEOUT_SECONDS = MDOM_HV_SETTLE_TIMEOUT_SECONDS
        HV_SETTLE_POLL_INTERVAL_SECONDS = MDOM_HV_SETTLE_POLL_INTERVAL_SECONDS
    else:
        raise RuntimeError(f"Unsupported board type: {getBoardName(session.getBoardType())}")
    logger.info(
        f"Waiting for {len(target_voltages)} channel voltages to reach within "
        f"{HV_SETTLE_TOLERANCE_VOLTS:.1f} V of target"
    )
    deadline = time.monotonic() + HV_SETTLE_TIMEOUT_SECONDS

    while True:
        pending = []
        for channel, target in target_voltages.items():
            try:
                measured = session.readSloADC_HVS_Voltage(channel)
            except Exception as exc:
                pending.append(f"ch{channel:02d}=unavailable({exc})")
                continue

            if abs(measured - target) > HV_SETTLE_TOLERANCE_VOLTS:
                pending.append(f"ch{channel:02d}={measured:.2f}/{target:.2f}V")

        if not pending:
            logger.info("All active PMT HV channels are within tolerance")
            return

        if time.monotonic() >= deadline:
            raise RuntimeError(
                "timed out waiting for PMT HV channels to settle: "
                + ", ".join(pending)
            )

        logger.info("Waiting on HV channels: " + ", ".join(pending))
        time.sleep(HV_SETTLE_POLL_INTERVAL_SECONDS)

def snap(CTRL_PORT, HOST):
    # Connect to server
    icms = ICMNet(CTRL_PORT, HOST)

    # Enable one PPS snapshot
    reply = icms.request("gps_enable")

    # Now check GPS status for ready
    sleep_time = 0
    gps_ready = False
    while (sleep_time <= POLL_MAX) and not gps_ready:
        time.sleep(POLL_INTERVAL)
        sleep_time += POLL_INTERVAL
        try:
            reply = icms.request("get_gps_ctrl")
            val = int(reply["value"], 16)
            if (val & GPS_CTRL.READY_MASK != 0):
                gps_ready = True
        except:
            logger.info("Error polling for GPS ready bit, exiting!")
            sys.exit(-1)

    if gps_ready:
        reply = icms.request("get_gps_time")
        gps_str = reply["value"]
        reply = icms.request("get_icm_time %d" % ICMNet.FH_DEVICE_NUM)
        icm_str = reply["value"]
        icm_time = int(icm_str, 16)
        return (gps_str, icm_str)
    else:
        logger.info("GPS never reported ready!")
        sys.exit(-1)


def parseRapCal(session):
    try:
        rapcal_hdr = session.read_n(4, 4)
    except IOError:
        logger.info("timeout error")
    header_info = rapcal.RapCalEvent.parse_rapcal_header(rapcal_hdr)
    packet_size = header_info.get('size')
    if packet_size:
        rapcal_pkt = session.read_n(packet_size)
    else:
        raise stf.STFException(header_info['error'])
    event = rapcal.RapCalEvent((header_info['version'], rapcal_pkt))
    event.analyze(rapcal.RapCalEvent.ALGO_LINEAR_FIT)
    logger.debug("WT: %s" % event.cable_delay(0.))
    return event

def parseRapCals(s1, s2, s3, s4):
    
    ics.single_command(["", "--host", HOST1, "--port", f"{CTRL_PORT_1}", "-w", f"{DEVICE1}"], cmd="rapcal", only_remote=True)
    ics.single_command(["", "--host", HOST2, "--port", f"{CTRL_PORT_2}", "-w", f"{DEVICE2}"], cmd="rapcal", only_remote=True)
    ics.single_command(["", "--host", HOST3, "--port", f"{CTRL_PORT_3}", "-w", f"{DEVICE3}"], cmd="rapcal", only_remote=True)
    ics.single_command(["", "--host", HOST4, "--port", f"{CTRL_PORT_4}", "-w", f"{DEVICE4}"], cmd="rapcal", only_remote=True)
    return (parseRapCal(s1), parseRapCal(s2), parseRapCal(s3), parseRapCal(s4))



def parseRapCalsSingle(session,host,ctrl_port,device):    
    ics.single_command(["", "--host", host, "--port", f"{ctrl_port}", "-w", f"{device}"], cmd="rapcal", only_remote=True)
    return parseRapCal(session)

def getBlock(session):
    # return session.DEggReadChargeBlock(10, 15, 14000)
    try:
        block = session.readWFFEXGZBlock()
    except OSError:
        logger.info("timed out reading")
    # logger.info(block)
    return block

device_type_map = {"mDOM":"MDOM_ADC","DEgg":"DEGG","pDOM":"DEGG"}

def compareTimes(bk, pr,device="mDOM"):
    out_utc_ts = []
    out_utc_feat = []
    out_ts = []
    out_feat = []
    if len(bk)>2:
        for i in range(len(bk)):
            ts_feat = bk[i][1]["time"]
            ts_feat >>= 12
            ts = bk[i][0]["timestamp"]
            utc_ts = pr.dom2surface(t_dom=ts,device_type=device_type_map[device])
            utc_feat = pr.dom2surface(t_dom=ts_feat,device_type="MDOM_PRECISE")
            # logger.info("TS: %s UTC: %s" % (ts, utc))
            bk[i][1]["time_utc"] = utc_feat
            bk[i][0]["timestamp_utc"] = utc_ts
            out_utc_ts.append(utc_ts)
            out_utc_feat.append(utc_feat)
            out_ts.append(ts)
            out_feat.append(ts_feat)
    else:
        for headers in bk[0::2]:
            ts = headers["timestamp"]
            utc_ts = pr.dom2surface(t_dom=ts,device_type=device_type_map[device])
            # logger.info("TS: %s UTC: %s" % (ts, utc))
            headers["timestamp_utc"] = utc_ts
            out_utc_ts.append(utc_ts)
            out_ts.append(ts)
        for featExData in bk[1::2]:
            ts_feat = featExData["time"]
            ts_feat >>= 12 #put time in 960 MHZ base (~1 ns accuracy)
            utc_feat = pr.dom2surface(t_dom=ts_feat,device_type="MDOM_PRECISE")
            featExData["time_utc"] = utc_feat
            out_utc_feat.append(utc_feat)
            out_feat.append(ts_feat)
    return bk,out_ts,out_feat,sorted(out_utc_ts), sorted(out_utc_feat)


from iceboot.iceboot_session import getIcebootSession
session = getIcebootSession(host=HOST, port=PORT)


devname = getBoardName(session.getBoardType())


software_version = f"0x{session.softwareVersion():04X}"
software_id = session.softwareId().strip()
logger.info(
    f"Connected device_type={devname} software_version={software_version} "
    f"software_id={software_id} ICM ID {session.icmID()} MB ID {session.mainboardID()} ICM FW {session.icmFWVersion()} ")

logger.info(f" Device {devname} TempAcc = {session.readAccelerometerTemperature():.1f}, TempMag = {session.readMagnetometerTemperature():.1f},TempPres = {session.readPressureSensorTemperature():.1f}")

logger.info(f"magnetometer reading {devname} {[session.readMagnetometerXYZ() for _ in range(10)]}")
logger.info(f"accelerometer reading {devname} {[session.readAccelerometerXYZ() for _ in range(10)]}")

logger.info(f" mdom discriminator threshold {DISC_THRESHOLD}")
logger.info(f"DEggfir threshold {FIR_THRESHOLD} and coefficients {FIR_COEFFICIENTS}")
logger.info(f"DEgg images used {DEGG_FPGA_IMAGE} and {MDOM_FPGA_IMAGE}")


logger.info(f"board type in use {devname}")

time_waveform_key = f"{HOST}_{PORT}_{devname}"

diffs_triple = []
diffs = []

class TimeWaveform():
    def __init__(self,runID,xDOM):
        self.runID = runID
        self.xDOM = xDOM
        self.block_list = []
        self.cal_times_list = []
        self.timestamp_list = []
        self.timestamp_utc_list = []
        self.feattime_list = []
        self.feattime_utc_list = []
        self.triple_coinc_timestamps = []


coinc_t = {}

wf_list = []

start_time = time.time()

rapcal_list = []

last_rapcal = time.time()
last_snap = time.time()
# gps = snap(CTRL_PORT, HOST)
gps = ""
# logger.debug("Requesting rapcal")
# device_rapcal = parseRapCalsSingle(session,HOST,CTRL_PORT,DEVICE)
# print(device_rapcal)
# rapcal_list.append([device_rapcal,gps])

# logger.info(f"gps check {gps[0]} {gps[1]}")



rapcal_maps = {
    time_waveform_key: [],
}


waveform_map = {
    time_waveform_key: [],
}


TimeWaveform_map = {"dev":devname}

for ikey in [time_waveform_key]:
    TimeWaveform_map[ikey] = []

def initSession_DEgg(session,host,ctrl_port,device,gps,time_waveform_key):
    # channel = 0
    # time_waveform_key = f"{host}_{ctrl_port-1000}_{getBoardName(session.getBoardType())}"
    channel_list = args.DEGG_CHANNELS
    # session.flashConfigureFPGA('degg_fw_v0x110.rbnf.gz')
    # session.flashConfigureFPGA('degg_fw_v0x110.rbf.gz')
    session.flashConfigureFPGA(DEGG_FPGA_IMAGE)
    time.sleep(2)
    hv_interlock = session.readHVInterlock()
    if not hv_interlock:
        logger.info(f"hv interlock is {hv_interlock}")
    #probably not needed if configured from flash
    #############################################
    # for ichannel in [0]:
    #     session.enableHV(ichannel)
    #     logger.info(f"the hv is {session.DEggHVEnabled(ichannel)}")
    ##############################################
    
    #configure from flash
    for channel in channel_list:
        session.enableHV(channel)
        logger.info(f"the hv is {session.DEggHVEnabled(channel)}")
    if CALIBRATE:
        logger.info(f"fresh calibrating the DEgg baseline and HV and saving to flash")
        session.calibrateDEggHV(1,0x3) #channel 0 and 1
        time.sleep(600) #wait for calibrate to finish and flash to update , need if works 
        session.updateDEggFlashBaseline(0x3) #channel 0 and 1
        logger.info(f"calibration completed")            
    session.configureDEggFromFlash()
    logger.info(f"waiting for PMT voltage to set")

    target_hv_by_channel = _read_flash_hv_targets(session)
    _wait_for_hv_targets(session, target_hv_by_channel)
    # time.sleep(30) #wait for PMT HV to set
    logger.info(f"DEgg voltage channel 0 : {session.readSloADC_HVS_Voltage(0)} V")
    logger.info(f"DEgg voltage channel 1 : {session.readSloADC_HVS_Voltage(1)} V")

    ###########################
    # cal = session.calibrateDEggBaseline(0)
    # if not cal["isValid"]:
    #     raise Exception()
    # dacval = int((WF_BASELINE - cal["intercept"]) / cal["slope"])
    # session.setDAC('A', dacval)
    # session.setDAC('D', 60000)
    ############################
    # session.setDEggConstReadout(channel=0,preConfig=10,nSamples=64) #try if works
    for channel in channel_list:
        session.setDEggVariableReadout(channel=channel,preConfig=10,postConfig=10) #try if works
        session.setFIRCoefficients(channel, FIR_COEFFICIENTS)
        session.setDEggFIRTriggerThreshold(channel, FIR_THRESHOLD)
        ########check scalar rate#############
        if CHECK_SCALAR_RATE == True:
            logger.info("Enabling FIR trigger on all channels")
            session.enableDEggFIRTrigger(channel)
            logger.info(
                f"Enabling scalers period_us={DEGG_SCALER_PERIOD_US} "
                f"deadtime_cycles={DEGG_SCALER_DEADTIME_CYCLES}"
            )
            session.enableScalers(channel,DEGG_SCALER_PERIOD_US, DEGG_SCALER_DEADTIME_CYCLES)
            time.sleep(4) #wait 4 s for scalers to accumulate
            scalar_counts = []
            for i in range(20):
                scalar_counts.append(session.getScalerCount(channel))
                time.sleep(1)
            logger.info(f"Scalar counts list for channel {channel}: {scalar_counts} Hz")
            logger.info(f"Scalar counts: {np.mean(scalar_counts):.0f} +/- {np.std(scalar_counts)/np.sqrt(len(scalar_counts)):.0f} Hz")
        if BUFFER:
            session.startDEggFIRHBufTrigStream(channel) #only for channel 0
        else:
            session.startDEggFIRTrigStream(channel, FIR_THRESHOLD) #only for channel 0
    # session.startDEggDualChannelFIRTrigStream(1500,1500) #for both channels
    last_rapcal = time.time()
    RAPCAL_DURATION = 0 #seconds
    last_snap = time.time()
    SNAP_DURATION = 3600 #seconds
    run_start_time = time.time()
    rpid = 0
    while time.time() - run_start_time < RUN_DURATION and rpid < MAX_RUNS:
        rpid += 1
        logger.info(f"Run Duration: {time.time() - run_start_time:.0f}/{RUN_DURATION} seconds")
        # time.sleep(5) #for longer runs
        if time.time() - last_rapcal >= RAPCAL_DURATION:
            last_rapcal = time.time()
            if time.time() - last_snap >= SNAP_DURATION:
                last_snap = time.time()
                logger.debug("Requesting surface pps")
                gps = snap(ctrl_port, host)
            logger.debug("Requesting rapcal")
            device_rapcal = parseRapCalsSingle(session,host,ctrl_port,device)
            logger.debug("Saving rapcal")
            rapcal_maps[time_waveform_key].append([device_rapcal,gps])

        block1 = []

        def getBlock1():
            block1.extend(getBlock(session))

        # Read a block of waveforms
        getBlock1()


        TW1 = TimeWaveform(rpid,time_waveform_key)

        block1_timestamps = [bk[0]["timestamp"] for bk in block1]

        if len(rapcal_maps[time_waveform_key]) > 0:
            # print(rapcal_maps[time_waveform_key])
            # print(rapcal_maps[time_waveform_key][0])
            # print(rapcal_maps[time_waveform_key][0][0])
            logger.info(f"Run {rpid} has {len(block1)} waveforms for {time_waveform_key} {block1_timestamps[0]} {block1_timestamps[-1]} {(block1_timestamps[-1] - block1_timestamps[0])/240000000} s")
            logger.info(f"closeness check {time_waveform_key}: {rapcal_maps[time_waveform_key][0][0][0].Tc_dom} ts {block1_timestamps[-1]/4} closeness {(rapcal_maps[time_waveform_key][0][0][0].Tc_dom - block1_timestamps[-1]/4)/60000000} s")
         
        if time.time() - last_rapcal >= RAPCAL_DURATION:
            last_rapcal = time.time()
            if time.time() - last_snap >= SNAP_DURATION:
                last_snap = time.time()
                logger.debug("Requesting surface pps")
                gps = snap(ctrl_port, host)
            logger.debug("Requesting rapcal")
            device_rapcal = parseRapCalsSingle(session,host,ctrl_port,device)
            logger.debug("Saving rapcal")
            rapcal_maps[time_waveform_key].append([device_rapcal,gps])


        wf_list.extend(block1)


        TW1.block_list += block1


        TimeWaveform_map[time_waveform_key].append(TW1.__dict__)

def get_cal_pulse_per(frequency):
    '''
    calculates calibration pulse period
    Args:
        frequency (Hz)
    Returns:
        calibration pulse period (in units of 17.06666667e-6s)   
    '''
    return int(1 / frequency / CAL_PULSE_PERIOD)

def get_frequency(cal_pulse_per):
    '''
    calculates calibration frequency in Hz
    Args:
        calibration pulse period (in units of 17.06666667e-6s) 
    Returns:
        frequency (Hz)
    '''
    return 1/(cal_pulse_per*CAL_PULSE_PERIOD)




def initSession_mDOM(session,host,ctrl_port,device,gps,time_waveform_key):
    DO_RAPCAL = False
    # time_waveform_key = f"{host}_{ctrl_port-1000}_{getBoardName(session.getBoardType())}"
    baseline = 3600
    threshold = baseline - 13
    # session.flashConfigureFPGA("mdom_rev2_0x2f.bin.gz")
    session.flashConfigureFPGA(MDOM_FPGA_IMAGE)
    hv_interlock = session.readHVInterlock()
    if not hv_interlock:
        logger.info(f"hv interlock is {hv_interlock}" )
    session.mDOMEnableHV()

    logger.info(f"the mDOM hv is {session.mDOMHVEnabled()}")
    #configure mDOM
    if CALIBRATE:
        logger.info(f"fresh calibrating the mDOM baseline and HV and saving to flash")
        session.mDOMCalibrateHV(1, 0xFFFFFF)
        time.sleep(600) #wait for calibrate to finish and flash to update , need if works
        session.mDOMUpdateAFEFlashConfiguration(750)
        logger.info(f"calibration completed")  
    session.mDOMConfigureFromFlash()
    target_hv_by_channel = _read_flash_hv_targets_mdom(session)
    _wait_for_hv_targets_mdom(session, target_hv_by_channel)
    # time.sleep(30) #wait for PMT HV to set
    for channel in np.arange(0,24):
        logger.info(f"voltage for channel {channel} : {session.mDOMUBaseGetMonitorVoltage(channel)} V")

    # trigger_mask = 0xFFFFFF #all channels
    # trigger_mask = 0x208208 #bottom four channels 3, 9, 15, 21
    # trigger_mask = 0x8 #bottom four channels 3
    # trigger_mask = 0x200 #bottom four channels 9
    # trigger_mask = 0x8000 #bottom four channels 15
    # trigger_mask = 0x200000 #bottom four channels 21
    # trigger_mask = 0x1
    # trigger_mask = mdom_channel_list_bottom_filter
    logger.info(f"trigger mask: {MDOM_TRIG_MASK}")
    # session.mDOMSetConstReadout(64) #no. of samples default
    session.mDOMSetVariableReadout(preSamples=10,postSamples=10)
    session.mDOMSetBaselines(baseline)
    # session.mDOMSetADCTriggerThresh(threshold)
    session.mDOMSetDiscriminatorThresholds(DISC_THRESHOLD)
    session.mDOMEnableDiscTrigger()
    if CHECK_SCALAR_RATE == True:
        logger.info(
            f"Enabling scalers period_us={MDOM_SCALER_PERIOD_US} "
            f"deadtime_cycles={MDOM_SCALER_DEADTIME_CYCLES}"
        )
        session.mDOMEnableScalers(MDOM_SCALER_PERIOD_US, MDOM_SCALER_DEADTIME_CYCLES)
        time.sleep(4) #wait 4 s for scalers to accumulate
        counts = {ch: [] for ch in range(24)}
        for i in range(20):
            count = session.mDOMGetAllScalerCounts()
            time.sleep(1)
            for ikey,ivalue in count.items():
                counts[ikey].append(ivalue)
        logger.info(f"Scalar counts list for all channels: {counts} Hz")
        for ch,scalar in counts.items():
            logger.info(f"ch {ch} {np.mean(scalar):.1f} +/- {np.std(scalar)/np.sqrt(len(scalar)):.1f} Hz")
        

    if BUFFER:
        # session.mDOMStartADCThreshHBufTrigStream(trigger_mask)
        session.mDOMStartDiscMaskHBufTrigStream(MDOM_TRIG_MASK)
    else:
        # session.mDOMStartADCThreshTrigStream(ipmt_channel)
        # session.mDOMStartADCThreshMaskTrigStream(trigger_mask)
        session.mDOMStartDiscMaskTrigStream(MDOM_TRIG_MASK)
    # session.startDEggDualChannelFIRTrigStream(1500,1500) #for both channels
    last_rapcal = time.time()
    RAPCAL_DURATION = 0 #seconds
    last_snap = time.time()
    SNAP_DURATION = 3600 #seconds
    rpid = 0
    run_start_time = time.time()
    total_shifted_wf_timestamps = []
    total_shifted_cal_times = []
    while time.time() - run_start_time < RUN_DURATION and rpid < MAX_RUNS:
        rpid += 1
        logger.info(f"Run Duration: {time.time() - run_start_time:.0f}/{RUN_DURATION} seconds, Run {rpid}/{MAX_RUNS}")
        # time.sleep(5) #for longer runs
        if DO_RAPCAL:
            if time.time() - last_rapcal >= RAPCAL_DURATION:
                last_rapcal = time.time()
                if time.time() - last_snap >= SNAP_DURATION:
                    last_snap = time.time()
                    logger.debug("Requesting surface pps")
                    gps = snap(ctrl_port, host)
                logger.debug("Requesting rapcal")
                device_rapcal = parseRapCalsSingle(session,host,ctrl_port,device)
                logger.debug("Saving rapcal")
                rapcal_maps[time_waveform_key].append([device_rapcal,gps])

        block1 = []
        cal_times = []

        def getBlock1():
            block1.extend(getBlock(session))

        def get_cal_times():
            cal_times.extend(get_calibration_times(session))

        # Read a block of waveforms
        getBlock1()
        get_cal_times()

        TW1 = TimeWaveform(rpid,time_waveform_key)

        block1_timestamps = [bk[0]["timestamp"] for bk in block1]

        cal_times_shifted = [i>>3 for i in cal_times]
        timestamp_shifted = [i>>1 for i in block1_timestamps]
        total_shifted_wf_timestamps.extend(timestamp_shifted)
        total_shifted_cal_times.extend(cal_times_shifted)
        print(f"cal times shifted {min(cal_times_shifted)} {max(cal_times_shifted)}")
        print(f"timesstamps shifted {min(timestamp_shifted)} {max(timestamp_shifted)}")
        # diffs = []
        # abs_diffs = []
        # for i in cal_times_shifted:
        #     for j in timestamp_shifted:
        #         diffs.append((j-i))
        #         abs_diffs.append(abs(j-i))
        # print(f"cal times and timestamps differences {min(diffs)} {max(diffs)} {min(diffs)/60} mus {max(diffs)/60} mus")
        # print(f"cal times and timestamps absolute differences {min(abs_diffs)} {max(abs_diffs)} {min(abs_diffs)/60} mus {max(abs_diffs)/60} mus")
        if DO_RAPCAL:
            if len(rapcal_maps[time_waveform_key]) > 0:
                # print(rapcal_maps[time_waveform_key]).
                # print(rapcal_maps[time_waveform_key][0])
                # print(rapcal_maps[time_waveform_key][0][0])
                logger.info(f"Run {rpid} has {len(block1)} waveforms for {time_waveform_key} {block1_timestamps[0]} {block1_timestamps[-1]} {(block1_timestamps[-1] - block1_timestamps[0])/120000000} s")
                print(f"closeness check {time_waveform_key}: {rapcal_maps[time_waveform_key][0]}")
                logger.info(f"closeness check {time_waveform_key}: {rapcal_maps[time_waveform_key][0][0].Tc_dom} ts {block1_timestamps[-1]/2} closeness {(rapcal_maps[time_waveform_key][0][0].Tc_dom - block1_timestamps[-1]/2)/60000000} s")
 
        if DO_RAPCAL and time.time() - last_rapcal >= RAPCAL_DURATION:
            last_rapcal = time.time()
            if time.time() - last_snap >= SNAP_DURATION:
                last_snap = time.time()
                logger.debug("Requesting surface pps")
                gps = snap(ctrl_port, host)
            logger.debug("Requesting rapcal")
            device_rapcal = parseRapCalsSingle(session,host,ctrl_port,device)
            logger.debug("Saving rapcal")
            rapcal_maps[time_waveform_key].append([device_rapcal,gps])
        TW1.block_list += block1
        TW1.cal_times_list += cal_times
        TimeWaveform_map[time_waveform_key].append(TW1.__dict__)
    total_diffs = []
    total_abs_diffs = []
    for i in cal_times_shifted:
        for j in timestamp_shifted:
            total_diffs.append((j-i))
            total_abs_diffs.append(abs(j-i))
    print(f"cal times and timestamps differences {min(total_diffs)} {max(total_diffs)} {min(total_diffs)/60} mus {max(total_diffs)/60} mus")
    print(f"cal times and timestamps absolute differences {min(total_abs_diffs)} {max(total_abs_diffs)} {min(total_abs_diffs)/60} mus {max(total_abs_diffs)/60} mus")


def initSession_pDOM(session,host,ctrl_port,device,gps,time_waveform_key):
    # time_waveform_key = f"{host}_{ctrl_port-1000}_{getBoardName(session.getBoardType())}"
    channel = 0
    # use_hit_buffer = False
    # session.flashConfigureFPGA('degg_fw_v0x110.rbnf.gz')
    # session.flashConfigureFPGA('degg_fw_v0x110.rbf.gz')
    session.flashConfigureFPGA(DEGG_FPGA_IMAGE)
    time.sleep(2)
    hv_interlock = session.readHVInterlock()
    if not hv_interlock:
        logger.info(f"hv interlock is {hv_interlock}")
    #probably not needed if configured from flash
    #############################################
    # for ichannel in [0]:
    #     session.enableHV(ichannel)
    #     logger.info(f"the hv is {session.DEggHVEnabled(ichannel)}")
    ##############################################
    
    #configure from flash
    session.enableHV(channel)
    logger.info(f"the hv is {session.DEggHVEnabled(channel)}")
    if CALIBRATE:
        logger.info(f"fresh calibrating the pDOM baseline and HV and saving to flash")
        session.calibrateDEggHV(1,0x1) #channel 0 and 1
        time.sleep(600) #wait for calibrate to finish and flash to update , need if works    
        session.updateDEggFlashBaseline(0x1) #channel 0 and 1
        logger.info(f"calibration completed")    
    session.configureDEggFromFlash()
    logger.info(f"waiting for PMT voltage to set")
    # time.sleep(30) #wait for PMT HV to set
    target_hv_by_channel = _read_flash_hv_targets(session)
    _wait_for_hv_targets(session, target_hv_by_channel)
    logger.info(f"pDOM voltage : {session.readSloADC_HVS_Voltage(0)} V")    
    ###########################
    # cal = session.calibrateDEggBaseline(0)
    # if not cal["isValid"]:
    #     raise Exception()
    # dacval = int((WF_BASELINE - cal["intercept"]) / cal["slope"])
    # session.setDAC('A', dacval)
    # session.setDAC('D', 60000)
    ############################
    # session.setDEggConstReadout(channel=0,preConfig=10,nSamples=64) #try if works
    session.setDEggVariableReadout(channel=channel,preConfig=10,postConfig=10) #try if works
    session.setFIRCoefficients(channel, FIR_COEFFICIENTS)
    session.setDEggFIRTriggerThreshold(channel, FIR_THRESHOLD)
    # session.enableDEggFIRTrigger(channel)
    ########check scalar rate#############
    if CHECK_SCALAR_RATE == True:
        logger.info("Enabling FIR trigger on all channels")
        session.enableDEggFIRTrigger(channel)
        logger.info(
            f"Enabling scalers period_us={PDOM_SCALER_PERIOD_US} "
            f"deadtime_cycles={PDOM_SCALER_DEADTIME_CYCLES}"
        )
        session.enableScalers(0,PDOM_SCALER_PERIOD_US, PDOM_SCALER_DEADTIME_CYCLES)
        time.sleep(4) #wait 4 s for scalers to accumulate
        scalar_counts = []
        for i in range(20):
            scalar_counts.append(session.getScalerCount(channel))
            time.sleep(1)
        logger.info(f"Scalar counts list for channel {channel}: {scalar_counts} Hz")
        logger.info(f"Scalar counts: {np.mean(scalar_counts):.0f} +/- {np.std(scalar_counts)/np.sqrt(len(scalar_counts)):.0f} Hz")
    # session.enableDEggFIRTrigger(channel)
    if BUFFER:
        session.startDEggFIRHBufTrigStream(channel) #only for channel 0
    else:
        session.startDEggFIRTrigStream(channel, DEFAULT_FIR_THRESHOLD) #only for channel 0
    # session.startDEggDualChannelFIRTrigStream(1500,1500) #for both channels
    # session.startDEggDualChannelFIRTrigStream(1500,1500) #for both channels
    last_rapcal = time.time()
    RAPCAL_DURATION = 0 #seconds
    last_snap = time.time()
    SNAP_DURATION = 3600 #seconds
    run_start_time = time.time()
    rpid = 0
    while time.time() - run_start_time < RUN_DURATION and rpid < MAX_RUNS:
        rpid += 1
        logger.info(f"Run Duration: {time.time() - run_start_time:.0f}/{RUN_DURATION} seconds")
        # time.sleep(5) #for longer runs
        if time.time() - last_rapcal >= RAPCAL_DURATION:
            last_rapcal = time.time()
            if time.time() - last_snap >= SNAP_DURATION:
                last_snap = time.time()
                logger.debug("Requesting surface pps")
                gps = snap(ctrl_port, host)
            logger.debug("Requesting rapcal")
            device_rapcal = parseRapCalsSingle(session,host,ctrl_port,device)
            logger.debug("Saving rapcal")
            rapcal_maps[time_waveform_key].append([device_rapcal,gps])

        block1 = []

        def getBlock1():
            block1.extend(getBlock(session))

        # Read a block of waveforms
        getBlock1()


        TW1 = TimeWaveform(rpid,time_waveform_key)

        block1_timestamps = [bk[0]["timestamp"] for bk in block1]


        if len(rapcal_maps[time_waveform_key]) > 0:
            # print(rapcal_maps[time_waveform_key])
            # print(rapcal_maps[time_waveform_key][0])
            # print(rapcal_maps[time_waveform_key][0][0])
            logger.debug(f"Run {rpid} has {len(block1)} waveforms for {time_waveform_key} {block1_timestamps[0]} {block1_timestamps[-1]} {(block1_timestamps[-1] - block1_timestamps[0])/240000000} s")
            logger.debug(f"closeness check {time_waveform_key}: {rapcal_maps[time_waveform_key][0][0][0].Tc_dom} ts {block1_timestamps[-1]/4} closeness {(rapcal_maps[time_waveform_key][0][0][0].Tc_dom - block1_timestamps[-1]/4)/60000000} s")
 
        if time.time() - last_rapcal >= RAPCAL_DURATION:
            last_rapcal = time.time()
            if time.time() - last_snap >= SNAP_DURATION:
                last_snap = time.time()
                logger.debug("Requesting surface pps")
                gps = snap(ctrl_port, host)
            logger.debug("Requesting rapcal")
            device_rapcal = parseRapCalsSingle(session,host,ctrl_port,device)
            logger.debug("Saving rapcal")
            rapcal_maps[time_waveform_key].append([device_rapcal,gps])



        TW1.block_list += block1

        TimeWaveform_map[time_waveform_key].append(TW1.__dict__)

def init_flasher(session,power_mask,LED_mask,bias_dac,n_pulse,cal_pulse_per):
    logger.info("setting and running flahser run")
    session.readLIDInterlock()
    session.enableCalibrationPower()
    session.setCalibrationSlavePowerMask(power_mask) #0x7 for both hemisphere daisy chain
    session.mDOMSetFlasherEnableMask(1,LED_mask) #0x1F for all LEDs
    session.mDOMSetFlasherEnableMask(2,LED_mask) #0x1F for all LEDs
    session.mDOMSetFlasherChargeBiasDAC(1, bias_dac) #SPE level default 26000, brightest 60000
    session.mDOMSetFlasherChargeBiasDAC(2, bias_dac)
    logger.info(f"flasher charge bias {session.mDOMPrintFlasherChargeBias()}")
    logger.info(f"charge bias ADC flasher 1 {session.mDOMReadFlasherChargeBiasADC(1)}")
    logger.info(f"charge bias ADC flasher 2 {session.mDOMReadFlasherChargeBiasADC(2)}")
    session.icmStopCalTrig()
    # for i in range(100):
    logger.info(f"before trigger {session.getLightSensor()}")
    # logger.info(f"current time {session.icmReadCurrentTime()}")
    # logger.info(f"cal time count before trigger {session.icmCalTrigFIFOWordCount()}")

    trig_start_time = session.icmStartCalTrig(n_pulse, cal_pulse_per)
    logger.info(f"first pulse time {trig_start_time}")

    # logger.info(f"cal time count after trigger {session.icmCalTrigFIFOWordCount()}")
    # for i in range(100):
    # logger.info(f"after trigger {session.getLightSensor()}")    
    # return session

def init_flashing_mdom(session,use_calibrated_hv):
    #to ensure no calibration trigger
    logger.info(f"cal time count before trigger {session.icmCalTrigFIFOWordCount()}")
    session.icmStopCalTrig()
    #Configure FPGA
    flash_config_list = session.flashLS()
    fpga_config_file = "mdom_fpga.gz"
    #check if FPGA is configured
    logger.info(f"FPGA configured if {session.fpgaVersion()} is not 65536")
    #configure fpga
    session.flashConfigureFPGA(fpga_config_file)
    time.sleep(1)
    logger.info(f"after configuring, FPGA version {session.fpgaVersion()} ")
    #commented out as the PMTs will not be recording
    # # logger.info(f"reading power moniter adcs {session.sloAdcReadAll()}")
    # #enabling PMT votage and using uBase
    # hv_interlock = session.readHVInterlock()
    # if not hv_interlock:
    #     logger.info(f"hv interlock is {hv_interlock}, set it using python3 ~/fh_server/scripts/pmt_hv_enable.py -p 6064 -w 7" )
    # # session.mDOMSetUBaseBaudRate(28800)
    # session.mDOMEnableHV()
    # logger.info(f"the hv is {session.mDOMHVEnabled()}")
    # if use_calibrated_hv:
    #     hvs = session.cmd("printFlashHV")
    #     logger.info(hvs)
    #     # logger.info(f"reading the calibrated HV from FPGA flash {session.cmd("printFlashHV")}")
    #     session.mDOMSetHVFromFlash()
    # else:
    #     #if setting pmt hv for each channel manually to set voltage
    #     for ichannel in range(0,24):
    #         # session.mDOMUBaseQuickscan(ichannel, 50) #setting voltage to 50 V #this works
    #         session.mDOMUBaseQuickscan(ichannel, 92) #setting voltage to 50 V
    #         # logger.info(f"using PMT voltage {mdom_pmt_calibration[ichannel]} {int(mdom_pmt_calibration[ichannel])}")
    #         # session.mDOMUBaseQuickscan(ichannel,int(mdom_pmt_calibration[ichannel])) #using saved calibration
    # #
    # time.sleep(30)
    # ######check if the voltages has already been set###################
    # for ichannel in range(0,24):
    #     try:
    #         logger.info(f"moniter voltage of channel {ichannel} {session.mDOMUBaseGetMonitorVoltage(ichannel)}")
    #         logger.info(f"target voltage {session.mDOMUBaseGetTargetVoltage(ichannel)}")
    #     except ValueError:
    #         logger.info(f"monitor voltage failed for channel {ichannel}")


def get_calibration_times(session):
    ###########################################
    ###########################################
    LIDInterlock = session.readLIDInterlock()
    logger.info(f"settings power mask {fl_chain_map[CHAIN]:#x}, LED mask {led_map[LED]:#x}, bias_dac {BRIGHTNESS}, voltage {session.mDOMPrintFlasherChargeBias()}")

    logger.info(LIDInterlock)
    if LIDInterlock == False:
        logger.info(f"LIDInterlock has to be set true to run flashers. (eg. python3 /home/pdaq/fh_server/scripts/lid_enable.py -p 6144 -w 7) ")
    else:
        logger.info("ready to run flashers")
        cal_pulse_per = get_cal_pulse_per(CAL_FREQ)
        init_flasher(session,power_mask=fl_chain_map[CHAIN],LED_mask=led_map[LED],bias_dac=BRIGHTNESS,n_pulse=NPULSE,cal_pulse_per=cal_pulse_per)
        logger.info(f"running flashers and waiting")
        time.sleep(duration)

    #reading calibration trigger timestamps
    try:
        cal_trig_times = session.icmReadCalTrigFIFO()
        cal_time_diffs = np.diff([i-min(cal_trig_times) for i in cal_trig_times])
        cal_time_diffs = [i/(60e6*8) for i in cal_time_diffs] #in s
        logger.info(cal_time_diffs[0:5]) #in s)
        logger.info(f"cal times {len(cal_trig_times)} {cal_trig_times[0:5]}")
        logger.info(f"shifted cal times {len(cal_trig_times)} {[i>>3 for i in cal_trig_times][0:5]}")
    except OSError:
        logger.info(f"likely no caltrigger")
    session.icmStopCalTrig()
    return cal_trig_times

def parseCalTime(cal_time_stamps, pr):
    cal_time_stamps_utc = []
    for ts in cal_time_stamps:
        utc_ts = pr.dom2surface(t_dom=ts,device_type="CAL_TIME")
        cal_time_stamps_utc.append(utc_ts)
    return cal_time_stamps_utc



def init_session(session,host,control_port,device,gps,time_waveform_key):
    if getBoardName(session.getBoardType()) == "mDOM":
        initSession_mDOM(session,host,control_port,device,gps,time_waveform_key)
    elif getBoardName(session.getBoardType()) in ["DEgg"]:
        initSession_DEgg(session,host,control_port,device,gps,time_waveform_key)
    elif getBoardName(session.getBoardType()) in ["pDOM"]:
        initSession_pDOM(session,host,control_port,device,gps,time_waveform_key)

# thread01 = threading.Thread(target=init_session, args=(session1,HOST1,CTRL_PORT_1,DEVICE1,gps1,time_waveform_key1))
# thread02 = threading.Thread(target=init_session, args=(session2,HOST2,CTRL_PORT_2,DEVICE2,gps2,time_waveform_key2))
# thread03 = threading.Thread(target=init_session, args=(session3,HOST3,CTRL_PORT_3,DEVICE3,gps3,time_waveform_key3))
# thread04 = threading.Thread(target=init_session, args=(session4,HOST4,CTRL_PORT_4,DEVICE4,gps4,time_waveform_key4))

# thread01.start()
# thread02.start()
# thread03.start()
# thread04.start()

# thread01.join()
# thread02.join()
# thread03.join()
# thread04.join()

cal_trig_frequency = args.CAL_FREQ
n_pulse = args.NPULSE
bias_dac = args.BRIGHTNESS
LED = str(args.LED)
chain = str(args.CHAIN)
fl_chain_map = {"1":0x02,"2":0x04,"both":0x07}
led_map = {"1": 0x01,"2": 0x02,"3": 0x04,"4": 0x08,"5": 0x10,"all": 0x1F}

init_session(session,HOST,CTRL_PORT,DEVICE,gps,time_waveform_key)
# init_flashing_mdom(session,use_calibrated_hv=False)
#stop the calibration trigger to ensure no more calibration triggers are sent
session.icmStopCalTrig()

end_time = time.time()
logger.info(f"done with all runs in {end_time - start_time:.2f} seconds, now calculating delays")


write_data = {
    "waveform_data": TimeWaveform_map,
    "rapcal_data": rapcal_maps,
}

if args.CHECK_OFFSET:
    pmt = 2 # for led 5, chain 1
    featex = "success"
    waveform_data = write_data['waveform_data']
    print(f"waveform data keys: {list(waveform_data.keys())}")
    waveform_data_mdom = waveform_data[list(waveform_data.keys())[-1]]
    total_wf_count = {}
    total_block_list = []
    total_cal_trig_list = []
    # for pmt in range(24):            
    for n,run in enumerate(waveform_data_mdom):
        total_cal_trig_list.extend(run['cal_times_list'])
        if featex=="ignore":
            total_block_list.extend([wf for wf in run['block_list'] if wf[0]["channel"] == pmt] )
        elif featex=="success":
            total_block_list.extend([wf for wf in run['block_list'] if wf[0]["channel"] == pmt and wf[1]['result'] == 0] )
        elif featex=="failure":
            total_block_list.extend([wf for wf in run['block_list'] if wf[0]["channel"] == pmt and wf[1]['result'] != 0] )

    print(f"total block list length: {len(total_block_list)}")
    print(f"total calibration trigger list length: {len(total_cal_trig_list)}")
    feat_time_list  = [wf[1]["time"]>> 13 for wf in total_block_list]

    cal_feat_diff = []
    cal_feat_diff_abs = []
    for ical in total_cal_trig_list:
        for ifeat in feat_time_list:
            if abs(ifeat - ical) < 1000:
                cal_feat_diff.append(ifeat - ical)
                cal_feat_diff_abs.append(abs(ifeat - ical))
    if len(cal_feat_diff) > 0:
        print(f"calibration trigger and feature time differences len {len(cal_feat_diff)} min {min(cal_feat_diff)} max {max(cal_feat_diff)} min {min(cal_feat_diff)/480*1000} mus max {max(cal_feat_diff)/480*1000} mus")
        # print(f"calibration trigger and feature time absolute differences {min(cal_feat_diff_abs)} {max(cal_feat_diff_abs)} {min(cal_feat_diff_abs)/480*1000} mus {max(cal_feat_diff_abs)/480*1000} mus")
    else:
        print(f"no calibration trigger and feature time differences found {len(cal_feat_diff)}")
    
import json
#############################################saving as a pkl file##############################
if SAVEFILE:
    file_name_prefix = data_folder+OUTFILE+f"_{time_waveform_key}_light{LIGHT}_chain{args.CHAIN}_led{args.LED}_f{args.CAL_FREQ}_n{args.NPULSE}_bias{args.BRIGHTNESS}_{time_string}_dur{RUN_DURATION}s"
    logger.info(f"saving file to {data_folder}")
    if args.OUTFILEFORMAT == "json":
        with open(file_name_prefix+".json", 'w') as outfile:
            json.dump(write_data,default=str,fp=outfile)
        logger.info(f"{file_name_prefix}.json is saved")
    elif args.OUTFILEFORMAT == "pkl":
        with open(file_name_prefix+".pkl", 'wb') as outfile:
            pkl.dump(write_data, outfile)

        logger.info(f"{file_name_prefix}.pkl is saved")
    elif args.OUTFILEFORMAT == "hdf5":
        import h5py
        with h5py.File(file_name_prefix+".hdf5", 'w') as outfile:
            for key, value in write_data.items():
                if isinstance(value, list):
                    outfile.create_dataset(key, data=np.array(value))
                elif isinstance(value, dict):
                    grp = outfile.create_group(key)
                    for subkey, subvalue in value.items():
                        grp.create_dataset(subkey, data=np.array(subvalue))
                else:
                    outfile.create_dataset(key, data=value)
        logger.info(f"{file_name_prefix}.hdf5 is saved")

    logger.info(f"done with the measurement")
    updated_logfile = Path(f"{file_name_prefix}.log")
    # logfile.rename(updated_logfile)
    shutil.copy(logfile, updated_logfile)
    logger.info(f"log file is {logfile}")
    logger.info(f"updated log file is {updated_logfile}")


for host, port, device in [
    (HOST, CTRL_PORT, DEVICE),
]:
    _set_pmt_hv_interlock(host, port, device, enabled=False)
    _set_mcu_flash_interlock(host, port, device, enabled=False)
    _set_lid_interlock(host, port, device, enabled=False)
    _reset_mcu(host, port, device)

logger.info(f"MCUs reset and interlocks disabled, done with the test")