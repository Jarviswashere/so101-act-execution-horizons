"""Window-local controls for one ACT-to-leader correction take."""

import logging
import time
from contextlib import contextmanager
from unittest.mock import patch

import cv2

log = logging.getLogger(__name__)


class CorrectiveControls:
    def __init__(self):
        self.events = None
        self.window_opened = False
        self.stopped = False
        self.saving = False
        self.takeover_requested = False
        self.buttons = {}
        self.pressed = None
        self.shown_phase = None
        self.notice = ""
        self.notice_until = 0.0
        self.pause_requested = False
        self.approach_deadline = None
        self.peak_opening = 0.0

    def observe_grasp(self, obs):
        if self.events is None or self.events.phase.value != "autonomous" or self.pause_requested:
            return
        # Use measured normalized joint positions, sampled at control rate.
        # Ignore home alignment and remember how far the jaws opened on approach.
        if obs["shoulder_lift.pos"] <= 0:
            return
        opening = obs["gripper.pos"]
        self.peak_opening = max(self.peak_opening, opening)
        if self.peak_opening >= 26 and self.peak_opening - opening >= 1.8:
            print(
                f"Grasp pause: measured opening {opening:.1f}, peak {self.peak_opening:.1f}",
                flush=True,
            )
            self._pause()

    @contextmanager
    def listen(self):
        from lerobot.rollout.strategies import dagger

        def attach(events, _config):
            self.events = events
            self.approach_deadline = time.monotonic() + 32.0
            if self.stopped:
                events.stop_recording.set()
            # Input is handled on the HighGUI thread. No global listener to stop.
            return None

        send_policy = dagger.send_next_action

        def guarded_policy_action(*args, **kwargs):
            if self.approach_deadline is not None and time.monotonic() >= self.approach_deadline:
                self._pause("approach time limit")
            if self.stopped or self.pause_requested:
                return None
            return send_policy(*args, **kwargs)

        with (
            patch.object(dagger, "_init_dagger_keyboard", attach),
            patch.object(dagger, "send_next_action", guarded_policy_action),
        ):
            yield

    def _pause(self, source="grasp monitor"):
        if self.events is not None and not self.pause_requested:
            self.pause_requested = True
            self.events.request_transition("pause_resume")
            log.info("Corrective control: pause requested by %s", source)

    def _stop(self):
        self.stopped = True
        if self.events is not None:
            self.events.stop_recording.set()
            # This observation is read after DAgger checks its stop flag. Unwind
            # the current tick before it can send one more policy/leader action.
            raise KeyboardInterrupt
        # The first preview can precede rollout setup and its teardown handler.
        # attach() forwards this stop before DAgger starts its control loop.

    def _phase(self):
        return self.events.phase.value if self.events is not None else "setup"

    def _enabled(self, action):
        if self.events is None or self.stopped or self.saving:
            return False
        phase = self._phase()
        return {
            "pause": phase == "autonomous" and not self.pause_requested,
            "takeover": phase == "paused" and not self.takeover_requested,
            "save": phase == "correcting",
        }[action]

    def _request(self, action, source):
        if not self._enabled(action):
            phase = self._phase()
            log.info("Corrective control: ignored %s from %s during %s", action, source, phase)
            self.notice = (
                "Wait for Follower paused to take over."
                if action == "takeover" and phase == "autonomous"
                else f"{action.capitalize()} unavailable during {phase}"
            )
            self.notice_until = time.monotonic() + 1.5
            return
        if action == "pause":
            self._pause(source)
        else:
            if action == "takeover":
                self.takeover_requested = True
            else:
                self.saving = True
            self.events.request_transition("correction")
            log.info(
                "Corrective control: %s requested by %s during %s", action, source, self._phase()
            )

    def _key(self, key):
        if key == 27:
            log.info("Corrective control: Escape during %s", self._phase())
            self._stop()
        elif key == ord(" "):
            self._request("pause", "Space")
        elif key in (9, ord("t"), ord("T")):
            self._request("takeover", "Tab" if key == 9 else "T")
        elif key in (ord("c"), ord("C")):
            self._request("save", "C")

    def _mouse(self, event, x, y, _flags, _param):
        hit = next(
            (
                action
                for action, (x0, y0, x1, y1) in self.buttons.items()
                if x0 <= x <= x1 and y0 <= y <= y1
            ),
            None,
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            # Latch eligibility on press; a phase change during a focus click
            # must not turn an originally disabled button into a command.
            self.pressed = (hit, self._phase(), self._enabled(hit)) if hit is not None else None
        elif event == cv2.EVENT_MOUSEMOVE and self.pressed and self.pressed[0] != hit:
            self.pressed = None
        elif event == cv2.EVENT_LBUTTONUP:
            pressed, self.pressed = self.pressed, None
            if pressed and hit == pressed[0] and self._phase() == pressed[1]:
                if pressed[2] or not self._enabled(hit):
                    self._request(hit, "preview click")

    def display(self, frame, window):
        if self.stopped:
            return
        phase = self._phase()
        if phase != self.shown_phase:
            log.info("Corrective control: preview phase %s", phase)
            self.shown_phase = phase
            self.notice = ""
        if self.events is None:
            title, cue = "Setting up", "Keep the arm area clear."
        elif self.saving:
            title, cue = "Finishing correction", "Wait for the arm to stop."
        elif phase == "autonomous":
            title, cue = "ACT approach", "Auto-pause on jaw closure. Space pauses earlier."
        elif phase == "paused":
            title, cue = "Follower paused", "Click Take over or press T / Tab"
        else:
            title, cue = "Recording correction", "Release the block into the bowl, then save."
        if self.notice and time.monotonic() < self.notice_until:
            cue = self.notice

        # Draw on a new canvas. The original images and probe video stay clean.
        canvas = cv2.copyMakeBorder(frame, 0, 86, 0, 0, cv2.BORDER_CONSTANT, value=(21, 24, 22))
        height = frame.shape[0]
        cv2.putText(
            canvas,
            title,
            (15, height + 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            cue,
            (15, height + 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (225, 235, 228),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Esc to stop",
            (max(15, frame.shape[1] - 148), height + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.63,
            (215, 218, 217),
            1,
            cv2.LINE_AA,
        )
        # Separate, fixed locations prevent a double-click on Take over from
        # hitting Save as the phase changes. Only the current action is active.
        x = frame.shape[1] - 405
        for action, label, width in (
            ("pause", "Pause", 100),
            ("takeover", "Take over", 146),
            ("save", "Save (C)", 120),
        ):
            rect = (x, height + 42, x + width, height + 79)
            self.buttons[action] = rect
            active = self._enabled(action)
            bg = (58, 105, 44) if active else (47, 47, 47)
            fg = (255, 255, 255) if active else (156, 156, 156)
            cv2.rectangle(canvas, rect[:2], rect[2:], bg, -1)
            cv2.putText(
                canvas,
                label,
                (x + 13, height + 67),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.63,
                fg,
                1,
                cv2.LINE_AA,
            )
            x += width + 11
        try:
            if self.window_opened and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                self._stop()
                return
            cv2.imshow(window, canvas)
            if not self.window_opened:
                cv2.setMouseCallback(window, self._mouse)
            self.window_opened = True
            key = cv2.waitKey(1)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                self._stop()
                return
        except cv2.error:
            self._stop()
            return
        self._key(key)
