#!/usr/bin/env python3
"""Reset an DEgg MCU through FieldHub, start IceBoot, and log scaler data."""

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


DEFAULT_HOST = "localhost"
DEFAULT_WP_CTRL_PORT = 6000
DEFAULT_WP_DEVICE_ADDR = 7
DEFAULT_FPGA_IMAGE = "degg_fpga.gz"
DEFAULT_BASELINE = 8000
DEFAULT_FIR_THRESHOLD = 1300
# DEFAULT_FIR_COEFFICIENTS = [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 2U, 4U, 4U, 2U, 0, 0, 0, ]
DEFAULT_FIR_COEFFICIENTS = [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 4, 2, 0, 0, 0, ]
SCALER_PERIOD_US = 1_000_000
SCALER_DEADTIME_CYCLES = 240
RESET_HOLD_SECONDS = 2.0
POST_RESET_DELAY_SECONDS = 2.0
SESSION_RETRY_TIMEOUT_SECONDS = 20.0
SESSION_RETRY_INTERVAL_SECONDS = 1.0
HV_SETTLE_TOLERANCE_VOLTS = 20.0
HV_SETTLE_TIMEOUT_SECONDS = 35.0
HV_SETTLE_POLL_INTERVAL_SECONDS = 1.0
NUM_CHANNELS = 2
FLASH_HV_PATTERN = re.compile(r"Channel:\s*(\d+)\s+HV:\s*([-+]?\d+(?:\.\d+)?)")
# Iceboot will retry failed I2C sensor reads for up to 2.0 sec.
SENSOR_READ_TIMEOUT = 3.0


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

    def isDEgg(self) -> bool:
        from boardtype import getBoardName

        return getBoardName(self.getBoardType()) in ("DEgg",)

    def softwareVersion(self) -> int:
        return int(self.cmd("softwareVersion .s drop", strip_stack=True).strip())

    def softwareId(self) -> str:
        return self.cmd("printSoftwareId").strip()

    def flashConfigureFPGA(self, remote_file_name: str) -> None:
        self.cmd(f's" {remote_file_name}" flashConfigureFPGA', timeout=10.0)

    def fpgaVersion(self) -> int:
        return int(self.cmd("fpgaVersion .s drop", strip_stack=True).strip())

    def enableHV(self, channel: int) -> None:
        self.cmd("%d enableHV" % channel)

    def disableHV(self, channel: int) -> None:
        self.cmd("%d disableHV" % channel)

    def configureDEggFromFlash(self) -> None:
        self.cmd("configureDEggFromFlash")

    def sloAdcReadChannel(self, channel: int) -> float:
        return float(self.cmd("%d sloAdcReadChannel" % (channel)).split()[3])

    def readSloADC_HVS_Voltage(self, channel: int) -> float:
        if channel in [0, 1]:
            return self.sloAdcReadChannel(8 + 2 * channel)
        else:
            return None

    def setDAC(self, channel: int, value: int) -> None:
        """
        Set DAC value according to channel letter, e.g. 'A'
        """
        if (value < 0) or (value > 65535):
            raise Exception("Bad DAC value: %d" % value)
        self.cmd("%d %d setDAC" % (ord(channel), value))

    def setBaselineDAC(self, channel: int, value: int) -> None:
        if (channel < 0) or (channel > 1):
            raise Exception("Bad channel: %s" % channel)
        dac_channel = 'A'
        if channel == 1:
            dac_channel = 'B'
        self.setDAC(dac_channel, value)

    def calibrateDEggBaseline(self, channel: int) -> dict:
        return json.loads(
            self.cmd("%d calibrateDEggBaseline" % channel, timeout=10))

    def setDEggBaseline(self, channel: int, baselineValue: float) -> None:
        cal = self.calibrateDEggBaseline(channel)
        slope = float(cal["slope"])
        intercept = float(cal["intercept"])
        if (not cal["isValid"]) or slope == 0.:
            raise Exception("Baseline calibration failed: %s" % cal)
        dac_setting = int((baselineValue - intercept) / slope)
        self.setBaselineDAC(channel, dac_setting)

    def setDEggVariableReadout(self, channel: int, preConfig: int,
                               postConfig: int) -> None:
        self.cmd("%d %d %d setDEggVariableReadout" %
                 (channel, preConfig, postConfig))

    def setFIRCoefficients(self, channel: int, coefficients: list) -> None:
        s = ("%d " % channel)
        for coeff in coefficients:
            s += ("%d " % coeff)
        s += "setDEggFIRCoefficients"
        self.cmd(s)

    def setDEggFIRTriggerThreshold(self, channel: int, threshold: int) -> None:
        self.cmd("%d %d setDEggFIRTriggerThreshold" % (channel, threshold))

    def enableDEggFIRTrigger(self, channel: int) -> None:
        self.cmd("%d enableDEggFIRTrigger" % (channel))

    def enableScalers(self, channel: int,
                      periodUS: int, deadtimeCycles: int) -> None:
        self.cmd("%d %d %d enableScalers" % (
            channel, periodUS, deadtimeCycles))
        
    def getScalerCount(self, channel: int) -> int:
        return int(self.cmd("%d getScalerCount .s drop" % (channel),
                            strip_stack=True))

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
    matches = FLASH_HV_PATTERN.findall(output)[:2]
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
                measured = session.readSloADC_HVS_Voltage(channel)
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
    fir_threshold: float
    fir_coefficients: list[int]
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
        "--fir_threshold",
        type=float,
        default=DEFAULT_FIR_THRESHOLD,
        help="FIR threshold applied to all channels before scaler readout",
    )
    parser.add_argument(
        "--fir-coefficients",
        nargs="+",
        default=DEFAULT_FIR_COEFFICIENTS,
        help="FIR threshold applied to all channels before scaler readout",
    )
    parser.add_argument(
        "--skip-front-end-setup",
        action="store_true",
        help="leave baseline and discriminator settings unchanged",
    )
    parser.add_argument(
        "--skip_baseline_setup",
        action="store_true",
        help="leave baseline settings unchanged",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="print extra connection retry logging",
    )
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
        if not session.isDEgg():
            raise RuntimeError(f"connected device is {device_type}, not DEgg")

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
        session.enableHV(0)
        session.enableHV(1)
        _log("Applying mDOM configuration from flash")
        session.configureDEggFromFlash()
        target_hv_by_channel = _read_flash_hv_targets(session)
        active_channels = list(range(NUM_CHANNELS))
        ignored_channels: list[int] = []
        _log("Using all channels for HV settling, discriminator trigger, and scaler readout")
        _wait_for_hv_targets(session, target_hv_by_channel)

        if args.skip_front_end_setup:
            _log("Skipping baseline/discriminator setup")
        else:
            _log(
                f"Setting baselines to {args.baseline} and FIR threshold "
                f"to {args.fir_threshold:.6f} V"
            )
            for channel in [0,1]:
                if not args.skip_baseline_setup:
                    _log(f"Setting baselines to {args.baseline} and FIR threshold")
                    session.setDEggBaseline(channel,args.baseline)
                    time.sleep(10)
                session.setDEggVariableReadout(channel,preConfig=10,postConfig=10)
                session.setFIRCoefficients(channel,args.fir_coefficients)
                session.setDEggFIRTriggerThreshold(channel,args.fir_threshold)
                # _validate_result(session.setDEggBaseline(channel,args.baseline), "setDEggBaseline")
                # _validate_result(session.setDEggVariableReadout(channel,preConfig=10,postConfig=10), "setDEggVariableReadout")
                # _validate_result(
                #     session.setFIRCoefficients(channel,args.fir_coefficients),
                #     "setFIRCoefficients",)
                # _validate_result(
                #     session.setDEggFIRTriggerThreshold(channel,args.fir_threshold),
                #     "setDEggFIRTriggerThreshold",
                # )

        _log("Enabling FIR trigger on all channels")
        for channel in [0,1]:
            session.enableDEggFIRTrigger(channel)

        _log(
            f"Enabling scalers period_us={SCALER_PERIOD_US} "
            f"deadtime_cycles={SCALER_DEADTIME_CYCLES}"
        )
        for channel in [0,1]:
            session.enableScalers(channel,SCALER_PERIOD_US, SCALER_DEADTIME_CYCLES)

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
            fir_threshold=args.fir_threshold,
            fir_coefficients=args.fir_coefficients,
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
            counts = {0:session.getScalerCount(0),1:session.getScalerCount(1)}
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
                session.disableHV(0)
                session.disableHV(1)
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
