#
# horus_docker
# Copyright (c) 2026 Temple Compute
#
# MIT License
#
"""
Unit tests for loading the resource probe without the resource monitor.
"""

import sys
from importlib.metadata import entry_points
from types import ModuleType

import pytest
from horus_runtime.logging import horus_logger


@pytest.mark.unit
class TestOptionalMonitor:
    """The entry point when the resource monitor cannot be imported."""

    @staticmethod
    def _load(
        monkeypatch: pytest.MonkeyPatch, monitor: ModuleType | None
    ) -> list[str]:
        """Load the entry point afresh with *monitor*, or with none at all."""

        class _NotInstalled:
            @staticmethod
            def find_spec(name: str, *_args: object) -> None:
                if name == "horus_resource_monitor":
                    raise ModuleNotFoundError(name, name=name)

        for name in list(sys.modules):
            if name.split(".")[0] == "horus_resource_monitor" or name in (
                "horus_docker.probe",
                "horus_docker.resource_probe",
            ):
                monkeypatch.delitem(sys.modules, name)
        if monitor is None:
            monkeypatch.setattr(
                sys, "meta_path", [_NotInstalled, *sys.meta_path]
            )
        else:
            monkeypatch.setitem(sys.modules, "horus_resource_monitor", monitor)
        levels: list[str] = []
        sink = horus_logger.log.add(
            lambda message: levels.append(message.record["level"].name),
            level="DEBUG",
        )
        try:
            entry_points(group="horus.resource_probe")["container"].load()
        finally:
            horus_logger.log.remove(sink)
        return levels

    def test_a_missing_monitor_is_only_a_debug_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The plugin does not need it, so nothing louder than debug."""
        assert self._load(monkeypatch, None) == ["DEBUG"]

    def test_a_broken_monitor_still_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Installed but unusable is a real problem and has to surface."""
        with pytest.raises(ModuleNotFoundError):
            self._load(monkeypatch, ModuleType("horus_resource_monitor"))
