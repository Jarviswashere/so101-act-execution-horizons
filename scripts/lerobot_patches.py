"""Small runtime patches for LeRobot 0.6.1 on this rig. Import it before any LeRobot camera is used.

Patch 1: OpenCVCamera._validate_fourcc without the read-back.
    LeRobot sets CAP_PROP_FOURCC and then calls get(CAP_PROP_FOURCC) to verify. On the Waveshare
    IMX179 (macOS, AVFoundation) that read-back stops the stream: every later read() returns False
    and connect() times out. Measured with scripts/camera_steps.py on 2026-10-10: the only start
    sequence that streams is the one without the get(). The macOS backend cannot report the FOURCC
    anyway (it returns -1), so the check is pure noise here. On macOS the set itself is skipped too:
    AVFoundation ignores it (returns False) and on the IMX179 a FOURCC set before the size change
    was followed by a stream that gave no frames (check_cameras run, 2026-10-10 evening).

Patch 2: capture at the sensor's native size, downscale in software.
    The IMX179 streams only in its default 1920x1080 mode on this Mac, and only if NO size is set
    before the first frame: setting 1280x720, or even 1920x1080 itself, right after open makes every
    read return False (scripts/camera_where.py and check_cameras.py logs, 2026-10-10 evening).
    A camera in config/cameras.yaml with capture_width/capture_height gets no size set at all; the
    driver's default is only checked against that size, and each frame is resized to the configured
    width/height before LeRobot sees it. Cameras are matched by OpenCV index, the same index
    cameras_arg.py passes to LeRobot.

Patch 5: retries on the torque on/off writes.
    LeRobot writes Torque_Enable and Lock once per motor with no retry. On 2026-10-17 the first
    write after connect got "Incorrect status packet" from id 4 and the whole run died before the
    arm moved (and once on 2026-10-12 from id 2 after a power cycle). The bus is fine a moment
    later, so enable_torque and disable_torque now retry each write up to 3 times.

Patch 4: gripper torque cap and a tolerant torque-off.
    LeRobot caps the follower gripper at 50 % torque on every connect; a stalled grasp on a rigid
    block still tripped the servo's overload protection (2026-10-12). The cap goes to 35 % (motor
    register Max_Torque_Limit 350, Protection_Current 175). And when a servo still reports the
    overload flag at disconnect, LeRobot raised and the recorder never uploaded; disable_torque now
    logs that flag and carries on, since the torque-off write itself went through.
"""

import logging
import platform
import time
from pathlib import Path

import cv2
import yaml
from lerobot.cameras.opencv import camera_opencv
from lerobot.motors.feetech import feetech
from lerobot.robots.so_follower import so_follower
from lerobot.utils.errors import DeviceNotConnectedError

CONFIG = Path(__file__).resolve().parent.parent / "config" / "cameras.yaml"

_orig_validate_size = camera_opencv.OpenCVCamera._validate_width_and_height
_orig_validate_fps = camera_opencv.OpenCVCamera._validate_fps
_orig_read_hw = camera_opencv.OpenCVCamera._read_from_hardware


def _validate_fourcc_no_readback(self) -> None:
    if self.videocapture is None:
        raise DeviceNotConnectedError(f"{self} videocapture is not initialized")
    if platform.system() == "Darwin":
        return
    self.videocapture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config.fourcc))


def sensor_sizes() -> dict[int, tuple[int, int]]:
    """OpenCV index -> (sensor width, sensor height) for cameras with the software downscale."""
    if not CONFIG.exists():
        return {}
    out = {}
    for cam in yaml.safe_load(CONFIG.read_text())["cameras"].values():
        if cam.get("capture_width") and cam.get("capture_height") and cam.get("index") is not None:
            out[int(cam["index"])] = (int(cam["capture_width"]), int(cam["capture_height"]))
    return out


def _validate_size_with_sensor(self) -> None:
    sensor = sensor_sizes().get(self.index_or_path) if isinstance(self.index_or_path, int) else None
    if sensor is None:
        self._sensor_size = None
        return _orig_validate_size(self)
    if self.videocapture is None:
        raise DeviceNotConnectedError(f"{self} videocapture is not initialized")
    sw, sh = sensor
    # No set() here on purpose, see the module docstring.
    got = (
        int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        int(round(self.videocapture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
    )
    if got != (sw, sh):
        raise RuntimeError(
            f"{self} default mode is {got[0]}x{got[1]}, expected the sensor size {sw}x{sh} "
            "from cameras.yaml."
        )
    self._sensor_size = (sw, sh)


def _validate_fps_after_first_frame(self) -> None:
    """On the native-size camera, wait for frames to flow before touching the fps. On a fresh plug
    an fps set before the first frame left the IMX179 silent (2026-10-12)."""
    if getattr(self, "_sensor_size", None) is not None and self.videocapture is not None:
        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end:
            ok, _ = self.videocapture.read()
            if ok:
                break
            time.sleep(0.1)
    return _orig_validate_fps(self)


def _read_hw_downscaled(self):
    frame = _orig_read_hw(self)
    sensor = getattr(self, "_sensor_size", None)
    if sensor is not None and (frame.shape[1], frame.shape[0]) == sensor:
        frame = cv2.resize(
            frame, (self.capture_width, self.capture_height), interpolation=cv2.INTER_AREA
        )
    return frame


GRIPPER_TORQUE_LIMIT = 350  # of 1000
GRIPPER_PROTECTION_CURRENT = 175  # of 500 (LeRobot's 250 = 50 %)

_orig_disable_torque = feetech.FeetechMotorsBus.disable_torque
_orig_enable_torque = feetech.FeetechMotorsBus.enable_torque
TORQUE_WRITE_RETRIES = 3


def _enable_torque_with_retries(self, motors=None, num_retry: int = 0) -> None:
    _orig_enable_torque(self, motors, num_retry=max(num_retry, TORQUE_WRITE_RETRIES))


def _guard_camera_wrist(robot, position: int) -> None:
    """Validate and install the measured wrist envelope for this unit."""
    bus = robot.bus
    from rig import envelope

    motor, offset, low, high = envelope(robot.id)
    joint = "wrist_roll"
    if bus.motors[joint].id != motor or bus.read("Homing_Offset", joint, normalize=False) != offset:
        raise RuntimeError("Wrist identity or encoder offset changed; remeasure camera clearance")
    if not low <= position <= high:
        raise RuntimeError(
            f"Wrist at {position} ticks outside camera limits; reposition with torque off"
        )

    if getattr(bus, "_camera_wrist_guard", False):
        return
    original = bus.sync_write

    def guarded_write(data_name, values, *, normalize=True, num_retry=0):
        if data_name == "Goal_Position":
            targets = (
                dict(values) if isinstance(values, dict) else dict.fromkeys(bus.motors, values)
            )
            if joint in targets:
                # Convert once, then clamp in encoder ticks after LeRobot's relative step limit.
                if normalize:
                    raw = bus._unnormalize({bus.motors[k].id: v for k, v in targets.items()})
                    targets = {k: raw[bus.motors[k].id] for k in targets}
                requested = targets[joint]
                targets[joint] = min(high, max(low, requested))
                bus._clipped_wrist = targets[joint] if targets[joint] != requested else None
                return original(data_name, targets, normalize=False, num_retry=num_retry)
        return original(data_name, values, normalize=normalize, num_retry=num_retry)

    original_send = robot.send_action

    def guarded_send(action):
        bus._clipped_wrist = None
        sent = original_send(action)
        if bus._clipped_wrist is not None:
            sent["wrist_roll.pos"] = bus._normalize({5: bus._clipped_wrist})[5]
        return sent

    robot.send_action = guarded_send
    bus.sync_write = guarded_write
    bus._camera_wrist_guard = True


def _configure_with_verified_hold(self) -> None:
    bus = self.bus
    raw = {"normalize": False, "num_retry": TORQUE_WRITE_RETRIES}
    try:
        bus.disable_torque()
        for joint in bus.motors:
            if bus.read("Torque_Enable", joint, **raw) != 0:
                raise RuntimeError(f"Cannot verify {joint} torque is off")

        # Keep torque off through both the standard motor setup and the gripper cap.
        bus.configure_motors()
        for joint in bus.motors:
            bus.write("Operating_Mode", joint, so_follower.OperatingMode.POSITION.value)
            bus.write("P_Coefficient", joint, self.config.position_p_coefficient)
            bus.write("I_Coefficient", joint, self.config.position_i_coefficient)
            bus.write("D_Coefficient", joint, self.config.position_d_coefficient)
        bus.write("Max_Torque_Limit", "gripper", GRIPPER_TORQUE_LIMIT)
        bus.write("Protection_Current", "gripper", GRIPPER_PROTECTION_CURRENT)
        bus.write("Overload_Torque", "gripper", 25)

        hold = {joint: bus.read("Present_Position", joint, **raw) for joint in bus.motors}
        _guard_camera_wrist(self, hold["wrist_roll"])
        for joint, position in hold.items():
            bus.write("Goal_Position", joint, position, **raw)
        for joint, position in hold.items():
            if bus.read("Goal_Position", joint, **raw) != position:
                raise RuntimeError(f"{joint} startup hold target did not read back correctly")
        for joint, position in hold.items():
            if bus.read("Present_Position", joint, **raw) != position:
                raise RuntimeError(f"{joint} moved during startup hold verification")
        bus.enable_torque()
    except BaseException as error:
        # An enable can fail after switching on some joints. Attempt every torque-off write.
        for joint in bus.motors:
            try:
                _orig_disable_torque(bus, joint, num_retry=TORQUE_WRITE_RETRIES)
            except Exception as disable_error:
                error.add_note(f"{joint} torque-off write failed: {disable_error}")
        raise


def _disable_torque_tolerant(self, motors=None, num_retry: int = 0) -> None:
    try:
        _orig_disable_torque(self, motors, num_retry=max(num_retry, TORQUE_WRITE_RETRIES))
    except RuntimeError as e:
        if "Overload" not in str(e) and "RxPacketError" not in str(e):
            raise
        logging.getLogger(__name__).warning(
            "torque off: a servo reports %s; carrying on (power-cycle the board to clear it)", e
        )


def apply() -> None:
    so_follower.SOFollower.configure = _configure_with_verified_hold
    feetech.FeetechMotorsBus.disable_torque = _disable_torque_tolerant
    feetech.FeetechMotorsBus.enable_torque = _enable_torque_with_retries
    camera_opencv.OpenCVCamera._validate_fourcc = _validate_fourcc_no_readback
    camera_opencv.OpenCVCamera._validate_width_and_height = _validate_size_with_sensor
    camera_opencv.OpenCVCamera._validate_fps = _validate_fps_after_first_frame
    camera_opencv.OpenCVCamera._read_from_hardware = _read_hw_downscaled


apply()
