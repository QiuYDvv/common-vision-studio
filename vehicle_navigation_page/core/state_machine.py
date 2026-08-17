"""导航指令、丢线搜索与恢复状态机。"""

from __future__ import annotations

import time
from collections import deque

from .config import RecoveryConfig
from .contracts import (
    LineEstimate,
    NavigationCommand,
    NavigationDecision,
    NavigationState,
    RecoveryStatus,
    RoadEvents,
)

VALID_ROUTE_COMMANDS = {"left", "right", "straight"}


class NavigationStateMachine:
    def __init__(self, config: RecoveryConfig) -> None:
        self.config = config
        self.route: deque[str] = deque()
        self.state = NavigationState.IDLE
        self.lost_frames = 0
        self.recovery_frames = 0
        self.search_started: float | None = None
        self.search_direction: str | None = None
        self.last_direction = "left"
        self._active_route: str | None = None
        self._intersection_active = False

    def reset(self) -> None:
        self.state = NavigationState.IDLE
        self.lost_frames = self.recovery_frames = 0
        self.search_started = None
        self.search_direction = None
        self._active_route = None
        self._intersection_active = False

    def set_route(self, values: list[str] | tuple[str, ...]) -> list[str]:
        normalized = [str(value).strip().lower() for value in values]
        if any(value not in VALID_ROUTE_COMMANDS for value in normalized):
            raise ValueError("路线只能包含 left、right、straight")
        self.route = deque(normalized)
        if not self._intersection_active:
            self._active_route = None
        return list(self.route)

    def route_status(self) -> dict[str, object]:
        return {"pending": list(self.route), "active": self._active_route}

    def _recovery_status(self, now: float, timed_out: bool = False) -> RecoveryStatus:
        elapsed = 0.0 if self.search_started is None else max(0.0, now - self.search_started)
        return RecoveryStatus(
            lost_frames=self.lost_frames,
            recovery_frames=self.recovery_frames,
            search_direction=self.search_direction,
            search_elapsed_seconds=elapsed,
            timed_out=timed_out,
        )

    def _intersection_command(self, events: RoadEvents) -> tuple[NavigationCommand, str, str | None]:
        if not self._intersection_active:
            self._intersection_active = True
            if self._active_route is None and self.route:
                self._active_route = self.route.popleft()
        requested = self._active_route
        available = set(events.available_directions)
        if requested in available:
            return NavigationCommand(requested), "route_plan", requested
        if requested is not None:
            return NavigationCommand.HOLD, "route_not_available", requested
        if "straight" in available:
            return NavigationCommand.STRAIGHT, "default_straight", None
        return NavigationCommand.HOLD, "route_required", None

    def update(
        self,
        line: LineEstimate,
        events: RoadEvents,
        *,
        now: float | None = None,
    ) -> tuple[NavigationDecision, RecoveryStatus]:
        current = time.monotonic() if now is None else float(now)
        if line.detected:
            if line.center_offset_norm is not None and abs(line.center_offset_norm) > 0.02:
                self.last_direction = "left" if line.center_offset_norm > 0 else "right"
            if self.state == NavigationState.LOST_SEARCH:
                self.recovery_frames += 1
                if self.recovery_frames < self.config.recovery_confirm_frames:
                    self.state = NavigationState.RECOVERY
                    return NavigationDecision(self.state, NavigationCommand.HOLD, "line_recovery_confirming"), self._recovery_status(current)
            elif self.state == NavigationState.RECOVERY:
                self.recovery_frames += 1
                if self.recovery_frames < self.config.recovery_confirm_frames:
                    return NavigationDecision(self.state, NavigationCommand.HOLD, "line_recovery_confirming"), self._recovery_status(current)
            self.lost_frames = self.recovery_frames = 0
            self.search_started = None
            self.search_direction = None
        else:
            self.lost_frames += 1
            self.recovery_frames = 0
            if self.lost_frames >= self.config.lost_after_frames:
                if self.search_started is None:
                    self.search_started = current
                    self.search_direction = self.last_direction
                elapsed = current - self.search_started
                if elapsed >= self.config.search_timeout_seconds:
                    self.state = NavigationState.FAULT
                    return NavigationDecision(self.state, NavigationCommand.STOP, "line_search_timeout"), self._recovery_status(current, True)
                self.state = NavigationState.LOST_SEARCH
                return NavigationDecision(self.state, NavigationCommand.SEARCH, "line_lost", self.search_direction), self._recovery_status(current)
            self.state = NavigationState.IDLE
            return NavigationDecision(self.state, NavigationCommand.HOLD, "line_temporarily_missing"), self._recovery_status(current)

        if events.stop_line:
            requested = None
            if events.intersection != "none":
                _, _, requested = self._intersection_command(events)
            self.state = NavigationState.STOPPING
            return NavigationDecision(self.state, NavigationCommand.STOP, "stop_line", requested), self._recovery_status(current)
        if events.intersection != "none":
            command, reason, requested = self._intersection_command(events)
            self.state = NavigationState.APPROACH_INTERSECTION
            return NavigationDecision(self.state, command, reason, requested), self._recovery_status(current)
        if self._intersection_active:
            self._intersection_active = False
            self._active_route = None
        self.state = NavigationState.TRACKING
        return NavigationDecision(self.state, NavigationCommand.STRAIGHT, "line_tracking"), self._recovery_status(current)
