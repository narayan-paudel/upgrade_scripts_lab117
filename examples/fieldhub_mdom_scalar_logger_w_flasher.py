#!/usr/bin/env python3
"""Reset an mDOM MCU through FieldHub, start IceBoot, and log scaler data."""

from __future__ import annotations

import argparse
import json
import re
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_HOST = "localhost"
DEFAULT_WP_CTRL_PORT = 6000
DEFAULT_WP_DEVICE_ADDR = 7
DEFAULT_FPGA_IMAGE = "mdom_fpga.gz"
DEFAULT_BASELINE = 3600
DEFAULT_DISC_THRESHOLD_VOLTS = 0.003
SCALER_PERIOD_US = 1_000_000
SCALER_DEADTIME_CYCLES = 120
RESET_HOLD_SECONDS = 2.0
POST_RESET_DELAY_SECONDS = 2.0
SESSION_RETRY_TIMEOUT_SECONDS = 20.0
SESSION_RETRY_INTERVAL_SECONDS = 1.0
HV_SETTLE_TOLERANCE_VOLTS = 1.0
HV_SETTLE_TIMEOUT_SECONDS = 30.0
HV_SETTLE_POLL_INTERVAL_SECONDS = 1.0
NUM_CHANNELS = 24
FLASH_HV_PATTERN = re.compile(r"Channel:\s*(\d+)\s+HV:\s*([-+]?\d+(?:\.\d+)?)")
# Iceboot will retry failed I2C sensor reads for up to 2.0 sec.
SENSOR_READ_TIMEOUT = 3.0

DEFAULT_BRIGHTNESS = 30000 #range 0-65535, for brighter than SPE (27000) 30000
DEFAULT_CAL_FREQ = 10 #Hz to be safe, previously working with 3000 Hz between modules

fl_chain_map = {"1":0x02,"2":0x04,"both":0x07}
led_map = {"1": 0x01,"2": 0x02,"3": 0x04,"4": 0x08,"5": 0x10,"all": 0x1F}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_timestamp() -> str:
    return _utc_now().isoformat(timespec="seconds").replace("+00:00", "Z")


def _log(message: str) -> None:
    print(f"{_utc_timestamp()} {message}", flush=True)


def _venv_hint() -> str:
    return (
        "Activate a venv with STM32Tools and fh_icm_api installed, for example "
        "'source /Users/jbraun/Documents/New project/STM32Workspace/tools/venv/bin/activate'."
    )


def _require_runtime_modules() -> None:
    missing = []
    for module_name in ("boardtype", "iceboot.iceboot_comms", "fh_icm_api.icmnet"):
        try:
            __import__(module_name, fromlist=["_sentinel"])
        except ModuleNotFoundError as exc:
            missing.append(exc.name or module_name)

    if missing:
        raise RuntimeError(
            "Missing required Python modules: "
            + ", ".join(missing)
            + ". "
            + _venv_hint()
        )


def _require_ok(reply: dict[str, Any], action: str) -> Any:
    status = reply.get("status")
    if status != "OK":
        raise RuntimeError(f"{action} failed: {status}")
    return reply.get("value")


def _reset_mcu(host: str, wp_ctrl_port: int, wp_device_addr: int) -> None:
    from fh_icm_api.icmnet import ICMNet

    _log(
        f"Asserting MCU reset via FieldHub host={host} "
        f"wp_ctrl_port={wp_ctrl_port} wp_device_addr={wp_device_addr}"
    )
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
    _log(
        f"{action} PMT HV interlock via FieldHub host={host} "
        f"wp_ctrl_port={wp_ctrl_port} wp_device_addr={wp_device_addr}"
    )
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


class _IcebootSessionAdapter:
    def __init__(self, host: str, port: int, debug: bool) -> None:
        from iceboot.iceboot_comms import IceBootComms

        self.comms = IceBootComms({"host": host, "port": port, "debug": debug})

    def close(self) -> None:
        self.comms.close()

    def cmd(self, command: str, timeout: float = 1.0, strip_stack: bool = False) -> str:
        return self.comms.cmd(command, timeout=timeout, strip_stack=strip_stack)

    def getBoardType(self) -> int:
        return self.comms.getBoardType()

    def isMDOM(self) -> bool:
        from boardtype import getBoardName

        return getBoardName(self.getBoardType()) in ("mDOM", "mDOMRev1")

    def softwareVersion(self) -> int:
        return int(self.cmd("softwareVersion .s drop", strip_stack=True).strip())

    def softwareId(self) -> str:
        return self.cmd("printSoftwareId").strip()

    def flashConfigureFPGA(self, remote_file_name: str) -> None:
        self.cmd(f's" {remote_file_name}" flashConfigureFPGA', timeout=10.0)

    def fpgaVersion(self) -> int:
        return int(self.cmd("fpgaVersion .s drop", strip_stack=True).strip())

    def mDOMEnableHV(self) -> None:
        self.cmd("mDOMEnableHV", timeout=25.0)

    def mDOMDisableHV(self) -> None:
        self.cmd("mDOMDisableHV")

    def mDOMConfigureFromFlash(self) -> None:
        self.cmd("mDOMConfigureFromFlash", timeout=10.0)

    def mDOMUBaseGetMonitorVoltage(self, channel: int) -> float:
        return float(self.cmd(f"{channel} mDOMUBasePrintMonitorVoltage", timeout=2.0))

    def mDOMSetBaselines(self, value: int) -> dict[str, Any]:
        return json.loads(self.cmd(f"{value} mDOMSetBaselines", timeout=3.0))

    def mDOMSetDiscriminatorThresholds(self, voltage: float) -> dict[str, Any]:
        uv = int(voltage * 1e6 + 0.5)
        return json.loads(self.cmd(f"{uv} mDOMSetDiscriminatorThresholdsUV", timeout=10.0))

    def mDOMEnableDiscTrigger(self) -> None:
        self.cmd("mDOMEnableDiscTrigger")

    def mDOMEnableScalers(self, period_us: int, deadtime_cycles: int) -> None:
        self.cmd(f"{period_us} {deadtime_cycles} mDOMEnableScalers")

    def mDOMGetAllScalerCounts(self) -> dict[int, int]:
        counts = self.cmd("mDOMPrintAllScalerCounts").split()
        if len(counts) != NUM_CHANNELS:
            raise RuntimeError(f"Expected {NUM_CHANNELS} scaler counts, got {len(counts)}")
        return {channel: int(counts[channel]) for channel in range(NUM_CHANNELS)}
    def readMagnetometerXYZ(self) -> list:
        out = self.cmd("getBFieldXYZ printBFieldXYZ",
                       timeout=SENSOR_READ_TIMEOUT)
        out = out.replace(',', ' ')
        out = out.replace('(', ' ')
        out = out.replace(')', ' ')
        data = out.split()
        return [float(x) for x in data[:3]]
    
    def readAccelerometerXYZ(self) -> list:
        out = self.cmd("getAccelerationXYZ printAccelerationXYZ",
                       timeout=SENSOR_READ_TIMEOUT)
        out = out.replace(',', ' ')
        out = out.replace('(', ' ')
        out = out.replace(')', ' ')
        data = out.split()
        return [float(x) for x in data[:3]]



    def readLIDInterlock(self) -> bool:
        return int(self.cmd("readLIDInterlock .s drop", strip_stack=True)) == 1

    def mDOMPrintFlasherChargeBias(self) -> str:
        return self.cmd("mDOMPrintFlasherChargeBias")


    def icmReadCalTrigFIFO(self) -> list:
        return [int(x, 16) for x in self.cmd("icmReadCalTrigFIFO").split()]

    def icmStopCalTrig(self) -> None:
        self.cmd("icmStopCalTrig")


def _start_session(host: str, port: int, debug: bool):
    deadline = time.monotonic() + SESSION_RETRY_TIMEOUT_SECONDS
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        try:
            return _IcebootSessionAdapter(host=host, port=port, debug=debug)
        except Exception as exc:  # pragma: no cover - hardware-facing retry path
            last_error = exc
            if debug:
                _log(f"IceBoot connect retry after error: {exc}")
            time.sleep(SESSION_RETRY_INTERVAL_SECONDS)

    raise RuntimeError(
        f"timed out connecting to IceBoot on {host}:{port}: {last_error}"
    )


def _bypass_bootloader(host: str, port: int, debug: bool) -> None:
    from iceboot.iceboot_comms import IceBootComms

    _log(f"Bypassing bootloader via IceBootComms on {host}:{port}")
    comms = IceBootComms({"host": host, "port": port, "debug": debug})
    comms.close()


def _validate_result(result: dict[str, Any], name: str) -> None:
    if result.get("isValid") is False:
        raise RuntimeError(f"{name} reported invalid result: {result}")


def _read_flash_hv_targets(session) -> dict[int, float]:
    output = session.cmd("printFlashHV")
    matches = FLASH_HV_PATTERN.findall(output)
    if len(matches) != NUM_CHANNELS:
        raise RuntimeError(f"Expected {NUM_CHANNELS} flash HV entries, got {len(matches)}")
    return {int(channel): float(voltage) for channel, voltage in matches}


def _wait_for_hv_targets(session, target_voltages: dict[int, float]) -> None:
    _log(
        f"Waiting for {len(target_voltages)} channel voltages to reach within "
        f"{HV_SETTLE_TOLERANCE_VOLTS:.1f} V of target"
    )
    deadline = time.monotonic() + HV_SETTLE_TIMEOUT_SECONDS

    while True:
        pending = []
        for channel, target in target_voltages.items():
            try:
                measured = session.mDOMUBaseGetMonitorVoltage(channel)
            except Exception as exc:
                pending.append(f"ch{channel:02d}=unavailable({exc})")
                continue

            if abs(measured - target) > HV_SETTLE_TOLERANCE_VOLTS:
                pending.append(f"ch{channel:02d}={measured:.2f}/{target:.2f}V")

        if not pending:
            _log("All active PMT HV channels are within tolerance")
            return

        if time.monotonic() >= deadline:
            raise RuntimeError(
                "timed out waiting for PMT HV channels to settle: "
                + ", ".join(pending)
            )

        _log("Waiting on HV channels: " + ", ".join(pending))
        time.sleep(HV_SETTLE_POLL_INTERVAL_SECONDS)


@dataclass
class SessionInfo:
    host: str
    wp_ctrl_port: int
    wp_device_addr: int
    data_port: int
    output_file: str
    software_version: str
    software_id: str
    device_type: str
    fpga_image: str
    fpga_version: int
    scaler_period_us: int
    scaler_deadtime_cycles: int
    baseline: int
    discriminator_threshold_volts: float
    front_end_setup_applied: bool
    active_channels: list[int]
    ignored_channels: list[int]
    target_hv_by_channel: dict[str, float]


class JsonRunWriter:
    def __init__(self, path: Path, session_info: SessionInfo):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8")
        self._first_sample = True
        self._closed = False

        self._handle.write("{\n")
        self._handle.write('  "session": ')
        json.dump(session_info.__dict__, self._handle, indent=2)
        self._handle.write(",\n")
        self._handle.write('  "samples": [\n')
        self._handle.flush()

    def write_sample(self, sample: dict[str, Any]) -> None:
        if not self._first_sample:
            self._handle.write(",\n")
        self._handle.write("    ")
        json.dump(sample, self._handle, sort_keys=True)
        self._handle.flush()
        self._first_sample = False

    def close(self) -> None:
        if self._closed:
            return
        self._handle.write("\n  ]\n}\n")
        self._handle.close()
        self._closed = True


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="target host for both FieldHub control and IceBoot data access",
    )
    parser.add_argument(
        "--wp_ctrl_port",
        "--wp-ctrl-port",
        type=int,
        default=DEFAULT_WP_CTRL_PORT,
        help="FieldHub control port used for the MCU reset commands",
    )
    parser.add_argument(
        "--wp_device_addr",
        "--wp-device-addr",
        "--wp_addr",
        "-w",
        type=int,
        default=DEFAULT_WP_DEVICE_ADDR,
        help="wire-pair device address of the mDOM",
    )
    parser.add_argument(
        "--output_file",
        "--output-file",
        required=True,
        help="path to the JSON output file",
    )
    parser.add_argument(
        "--fpga-image",
        default=DEFAULT_FPGA_IMAGE,
        help="FPGA flash filename to load after connecting",
    )
    parser.add_argument(
        "--baseline",
        type=int,
        default=DEFAULT_BASELINE,
        help="baseline target applied to all channels before scaler readout",
    )
    parser.add_argument(
        "--disc-threshold-volts",
        type=float,
        default=DEFAULT_DISC_THRESHOLD_VOLTS,
        help="discriminator threshold applied to all channels before scaler readout",
    )
    parser.add_argument(
        "--skip-front-end-setup",
        action="store_true",
        help="leave baseline and discriminator settings unchanged",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print extra connection retry logging",
    )
    parser.add_argument(
        "--chain", dest="CHAIN",default="1", type=str, help="which led chain to flash 1,2,or both")
    parser.add_argument(
        "-led","--led", dest="LED",default="3", type=str, help="which led to flash 1,2,3,4,5,all")
    parser.add_argument(
        "-f","--cal_freq", dest="CAL_FREQ",default=DEFAULT_CAL_FREQ, type=float, help="calibration frequency")
    parser.add_argument(
        "-npulse","--npulse", dest="NPULSE",default=0, type=int, help="no of calibration pulses")
    parser.add_argument(
        "--flasher_duration", dest="FLASHER_DURATION",default=0, type=int, help="flasher duration in s")
    parser.add_argument(
        "-b","--bias_dac", dest="BRIGHTNESS",default=DEFAULT_BRIGHTNESS, type=int, help="LED brightness DAC 0-60000 SPE 27000")
    parser.add_argument(
        "-t","--duration", dest="DURATION",default=10, type=int, help="run duration in seconds")





    return parser


class _StopRequested:
    def __init__(self) -> None:
        self.stop = False

    def request_stop(self, signum: int, _frame: Any) -> None:
        self.stop = True
        _log(f"Received signal {signum}; stopping after the current read")


def _format_stdout_counts(counts: dict[int, int], channels: list[int]) -> str:
    if not channels:
        return "no-active-channels"
    return " ".join(f"ch{channel:02d}={counts[channel]}" for channel in channels)

def init_flasher(session,power_mask,LED_mask,bias_dac,n_pulse,cal_pulse_per):
    _log("setting and running flahser run")
    session.readLIDInterlock()
    session.enableCalibrationPower()
    session.setCalibrationSlavePowerMask(power_mask) #0x7 for both hemisphere daisy chain
    session.mDOMSetFlasherEnableMask(1,LED_mask) #0x1F for all LEDs
    session.mDOMSetFlasherEnableMask(2,LED_mask) #0x1F for all LEDs
    session.mDOMSetFlasherChargeBiasDAC(1, bias_dac) #SPE level default 26000, brightest 60000
    session.mDOMSetFlasherChargeBiasDAC(2, bias_dac)
    _log(f"flasher charge bias {session.mDOMPrintFlasherChargeBias()}")
    _log(f"charge bias ADC flasher 1 {session.mDOMReadFlasherChargeBiasADC(1)}")
    _log(f"charge bias ADC flasher 2 {session.mDOMReadFlasherChargeBiasADC(2)}")
    session.icmStopCalTrig()
    # for i in range(100):
    _log(f"before trigger {session.getLightSensor()}")
    # _log(f"current time {session.icmReadCurrentTime()}")
    # _log(f"cal time count before trigger {session.icmCalTrigFIFOWordCount()}")

    trig_start_time = session.icmStartCalTrig(n_pulse, cal_pulse_per)
    _log(f"first pulse time {trig_start_time}")

    # _log(f"cal time count after trigger {session.icmCalTrigFIFOWordCount()}")
    # for i in range(100):
    # _log(f"after trigger {session.getLightSensor()}")    
    # return session

def get_calibration_times(session, CHAIN, LED, BRIGHTNESS, NPULSE, CAL_FREQ, duration):
    ###########################################
    ###########################################
    LIDInterlock = session.readLIDInterlock()
    _log(f"settings power mask {fl_chain_map[CHAIN]:#x}, LED mask {led_map[LED]:#x}, bias_dac {BRIGHTNESS}, voltage {session.mDOMPrintFlasherChargeBias()}")

    _log(LIDInterlock)
    if LIDInterlock == False:
        _log(f"LIDInterlock has to be set true to run flashers. (eg. python3 /home/pdaq/fh_server/scripts/lid_enable.py -p 6144 -w 7) ")
    else:
        _log("ready to run flashers")
        cal_pulse_per = get_cal_pulse_per(CAL_FREQ)
        init_flasher(session,power_mask=fl_chain_map[CHAIN],LED_mask=led_map[LED],bias_dac=BRIGHTNESS,n_pulse=NPULSE,cal_pulse_per=cal_pulse_per)
        _log(f"running flashers and waiting")
        time.sleep(duration)

    #reading calibration trigger timestamps
    try:
        cal_trig_times = session.icmReadCalTrigFIFO()
        cal_time_diffs = np.diff([i-min(cal_trig_times) for i in cal_trig_times])
        cal_time_diffs = [i/(60e6*8) for i in cal_time_diffs] #in s
        _log(cal_time_diffs[0:5]) #in s)
        _log(f"cal times {len(cal_trig_times)} {cal_trig_times[0:5]}")
        _log(f"shifted cal times {len(cal_trig_times)} {[i>>3 for i in cal_trig_times][0:5]}")
    except OSError:
        _log(f"likely no caltrigger")
    session.icmStopCalTrig()
    return cal_trig_times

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


def main(argv: list[str]) -> int:
    parser = _argument_parser()
    args = parser.parse_args(argv[1:])
    _require_runtime_modules()

    data_port = args.wp_ctrl_port - 1000 + args.wp_device_addr
    output_path = Path(args.output_file).expanduser().resolve()
    session = None
    writer: JsonRunWriter | None = None
    pmt_hv_interlock_enabled = False
    active_channels: list[int] = list(range(NUM_CHANNELS))

    #######################################################
    cal_trig_frequency = args.CAL_FREQ
    n_pulse = args.NPULSE
    bias_dac = args.BRIGHTNESS
    LED = str(args.LED)
    chain = str(args.CHAIN)
    fl_chain_map = {"1":0x02,"2":0x04,"both":0x07}
    led_map = {"1": 0x01,"2": 0x02,"3": 0x04,"4": 0x08,"5": 0x10,"all": 0x1F}
    #######################################################

    _log(
        f"Starting scaler logger host={args.host} wp_ctrl_port={args.wp_ctrl_port} "
        f"wp_device_addr={args.wp_device_addr} data_port={data_port} "
        f"output_file={output_path}"
    )

    try:
        _reset_mcu(args.host, args.wp_ctrl_port, args.wp_device_addr)
        _set_pmt_hv_interlock(
            args.host, args.wp_ctrl_port, args.wp_device_addr, enabled=True
        )
        pmt_hv_interlock_enabled = True

        _bypass_bootloader(args.host, data_port, args.debug)
        _log(f"Connecting to IceBoot on {args.host}:{data_port}")
        session = _start_session(args.host, data_port, args.debug)

        from boardtype import getBoardName

        device_type = getBoardName(session.getBoardType())
        if not session.isMDOM():
            raise RuntimeError(f"connected device is {device_type}, not mDOM")

        software_version = f"0x{session.softwareVersion():04X}"
        software_id = session.softwareId().strip()
        _log(
            f"Connected device_type={device_type} software_version={software_version} "
            f"software_id={software_id}"
        )

        _log(f"Loading FPGA image {args.fpga_image}")
        session.flashConfigureFPGA(args.fpga_image)
        fpga_version = session.fpgaVersion()
        _log(f"FPGA configured fpga_version=0x{fpga_version:04X}")
        _log("Enabling mDOM HV")
        session.mDOMEnableHV()
        _log("Applying mDOM configuration from flash")
        session.mDOMConfigureFromFlash()
        target_hv_by_channel = _read_flash_hv_targets(session)
        active_channels = list(range(NUM_CHANNELS))
        ignored_channels: list[int] = []
        _log("Using all channels for HV settling, discriminator trigger, and scaler readout")
        _wait_for_hv_targets(session, target_hv_by_channel)

        if args.skip_front_end_setup:
            _log("Skipping baseline/discriminator setup")
        else:
            _log(
                f"Setting baselines to {args.baseline} and discriminator threshold "
                f"to {args.disc_threshold_volts:.6f} V"
            )
            _validate_result(session.mDOMSetBaselines(args.baseline), "mDOMSetBaselines")
            _validate_result(
                session.mDOMSetDiscriminatorThresholds(args.disc_threshold_volts),
                "mDOMSetDiscriminatorThresholds",
            )

        _log("Enabling discriminator trigger on all channels")
        session.mDOMEnableDiscTrigger()

        _log(
            f"Enabling scalers period_us={SCALER_PERIOD_US} "
            f"deadtime_cycles={SCALER_DEADTIME_CYCLES}"
        )
        session.mDOMEnableScalers(SCALER_PERIOD_US, SCALER_DEADTIME_CYCLES)

        session_info = SessionInfo(
            host=args.host,
            wp_ctrl_port=args.wp_ctrl_port,
            wp_device_addr=args.wp_device_addr,
            data_port=data_port,
            output_file=str(output_path),
            software_version=software_version,
            software_id=software_id,
            device_type=device_type,
            fpga_image=args.fpga_image,
            fpga_version=fpga_version,
            scaler_period_us=SCALER_PERIOD_US,
            scaler_deadtime_cycles=SCALER_DEADTIME_CYCLES,
            baseline=args.baseline,
            discriminator_threshold_volts=args.disc_threshold_volts,
            front_end_setup_applied=not args.skip_front_end_setup,
            active_channels=active_channels,
            ignored_channels=ignored_channels,
            target_hv_by_channel={
                str(channel): voltage
                for channel, voltage in sorted(target_hv_by_channel.items())
            },
        )
        writer = JsonRunWriter(output_path, session_info)

        stopper = _StopRequested()
        signal.signal(signal.SIGINT, stopper.request_stop)
        signal.signal(signal.SIGTERM, stopper.request_stop)

        next_read_time = time.monotonic() + 1.0
        _log("Scaler acquisition started")
        while not stopper.stop:
            sleep_time = next_read_time - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)

            timestamp = _utc_timestamp()
            get_calibration_times(session,CHAIN=chain,LED=LED,BRIGHTNESS=bias_dac,NPULSE=n_pulse,CAL_FREQ=cal_trig_frequency,duration=args.FLASHER_DURATION)
            counts = session.mDOMGetAllScalerCounts()
            sample = {
                "utc_timestamp": timestamp,
                "magnetometer_captures": session.readMagnetometerXYZ(),
                "accelerometer_captures": session.readAccelerometerXYZ(),
                "scaler_counts": {
                    str(channel): counts[channel] for channel in active_channels
                },
            }
            writer.write_sample(sample)
            print(
                f"{timestamp} scalers {_format_stdout_counts(counts, active_channels)}",
                flush=True,
            )

            next_read_time += 1.0
            if next_read_time < time.monotonic():
                next_read_time = time.monotonic() + 1.0

        _log("Scaler acquisition stopped")
        return 0
    finally:
        if writer is not None:
            writer.close()
        if session is not None:
            try:
                _log("Disabling mDOM HV")
                session.mDOMDisableHV()
                session.icmStopCalTrig()
            except Exception as exc:
                _log(f"Warning: failed to disable mDOM HV cleanly: {exc}")
            session.close()
        if pmt_hv_interlock_enabled:
            try:
                _set_pmt_hv_interlock(
                    args.host, args.wp_ctrl_port, args.wp_device_addr, enabled=False
                )
            except Exception as exc:
                _log(f"Warning: failed to disable PMT HV interlock cleanly: {exc}")

        


if __name__ == "__main__":
    sys.exit(main(sys.argv))
