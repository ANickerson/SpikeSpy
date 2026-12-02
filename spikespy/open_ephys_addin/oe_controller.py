"""Open Ephys Controller for SpikeSpy.

Provides bidirectional HTTP communication with the Open Ephys GUI v1.0+ HTTP API
(default: http://127.0.0.1:37497).
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from PySide6.QtCore import QObject, Signal, Slot

logger = logging.getLogger(__name__)


class OpenEphysController(QObject):
    """Bidirectional Open Ephys v1.0+ HTTP Controller.

    Communicates with the built-in HTTP server in Open Ephys GUI v1.0+
    (default: http://127.0.0.1:37497) using standard library urllib and json.
    """

    statusChanged = Signal(str)
    messageSent = Signal(str, bool)
    configUpdated = Signal(int, str, bool)
    errorOccurred = Signal(str)
    processorsQueried = Signal(list)
    streamerDiscovered = Signal(object)
    statusChangeCompleted = Signal(str, bool)

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 37497,
        parent: Optional[QObject] = None,
        timeout: float = 0.5,
    ) -> None:
        super().__init__(parent)
        self.host = host
        self.port = port
        self.timeout = timeout
        self.target_processor_id: Optional[int] = None
        self._last_status: str = "DISCONNECTED"
        self._last_failure_ts: float = 0.0
        self._failure_backoff_s: float = 2.0

        self._async_queue: Deque[Dict[str, Any]] = deque(maxlen=16)
        self._async_lock = threading.Lock()
        self._async_worker_running = False

        self._poll_lock = threading.Lock()
        self._poll_in_flight = False

    def _safe_emit(self, signal: Any, *args: Any) -> None:
        """Emit a Qt signal safely from any thread, ignoring deleted-QObject errors."""
        try:
            signal.emit(*args)
        except RuntimeError:
            pass

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _http_request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_override: Optional[float] = None,
    ) -> tuple[int, Any]:
        """Perform an HTTP request to the Open Ephys server."""
        url = f"{self.base_url}{path}"
        data = None
        headers = {
            "User-Agent": "SpikeSpy-Addin/1.0",
            "Accept": "application/json",
        }
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type": "application/json"] if False else headers.__setitem__("Content-Type", "application/json")

        req_timeout = timeout_override if timeout_override is not None else self.timeout
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            if self.host in ("127.0.0.1", "localhost", "::1"):
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                resp_ctx = opener.open(req, timeout=req_timeout)
            else:
                resp_ctx = urllib.request.urlopen(req, timeout=req_timeout)
            with resp_ctx as resp:
                status_code = resp.status
                body = resp.read().decode("utf-8")
                self._last_failure_ts = 0.0
                if body:
                    try:
                        return status_code, json.loads(body)
                    except json.JSONDecodeError:
                        return status_code, body
                return status_code, {}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8") if e.fp else ""
            logger.warning("HTTPError %d for %s %s: %s", e.code, method, url, err_body)
            return e.code, {"error": str(e), "body": err_body}
        except Exception as e:
            self._last_failure_ts = time.monotonic()
            logger.debug("Request failed for %s %s: %s", method, url, e)
            return -1, {"error": str(e)}

    def get_status(self) -> str:
        """Get the current acquisition status of Open Ephys GUI.

        Returns:
            "IDLE", "ACQUIRE", "RECORD", or "DISCONNECTED" on error.
        """
        code, data = self._http_request("GET", "/api/status")
        if code == 200 and isinstance(data, dict):
            status = data.get("mode", data.get("status", "IDLE")).upper()
            if status != self._last_status:
                self._last_status = status
                self._safe_emit(self.statusChanged, status)
            return status
        elif code == 200 and isinstance(data, str):
            status = data.strip().strip('"').upper()
            if status != self._last_status:
                self._last_status = status
                self._safe_emit(self.statusChanged, status)
            return status
        else:
            if self._last_status != "DISCONNECTED":
                self._last_status = "DISCONNECTED"
                self._safe_emit(self.statusChanged, "DISCONNECTED")
            return "DISCONNECTED"

    def set_status(self, mode: str) -> bool:
        """Set the acquisition mode of Open Ephys GUI.

        Args:
            mode: "ACQUIRE", "RECORD", or "IDLE"

        Returns:
            True if successful, False otherwise.
        """
        valid_modes = {"ACQUIRE", "RECORD", "IDLE"}
        mode_upper = mode.upper()
        if mode_upper not in valid_modes:
            logger.error("Invalid status mode requested: %s", mode)
            return False

        code, resp = self._http_request("PUT", "/api/status", {"mode": mode_upper})
        success = code in (200, 204)
        if success:
            self._last_status = mode_upper
            self._safe_emit(self.statusChanged, mode_upper)
        else:
            self._safe_emit(self.errorOccurred, f"Failed to set status to {mode}: {resp}")
        return success

    def get_processors(self) -> List[Dict[str, Any]]:
        """Get the list of active processors in the signal chain."""
        code, data = self._http_request("GET", "/api/processors")
        if code == 200:
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and "processors" in data:
                return data["processors"]
            return [data] if isinstance(data, dict) else []
        self._safe_emit(self.errorOccurred, f"Failed to get processors: HTTP {code}")
        return []

    def send_message(self, text: str) -> bool:
        """Send a text message broadcast via Open Ephys MessageCenter.

        This broadcasts the message to the signal chain and logs it to
        MessageCenter/text.npy during recording.

        Args:
            text: Message string (or serialized JSON string)

        Returns:
            True if successful, False otherwise.
        """
        code, resp = self._http_request("PUT", "/api/message", {"text": text})
        success = code in (200, 204)
        self._safe_emit(self.messageSent, text, success)
        if not success:
            self._safe_emit(self.errorOccurred, f"Failed to send message: HTTP {code}")
        return success

    def send_processor_config(self, processor_id: int, config_text: str) -> Dict[str, Any]:
        """Send a direct configuration update to a specific processor.

        Args:
            processor_id: Open Ephys processor ID (from get_processors)
            config_text: Configuration string or serialized JSON

        Returns:
            Response dict with response status or error.
        """
        code, resp = self._http_request(
            "PUT",
            f"/api/processors/{processor_id}/config",
            {"text": config_text},
        )
        success = code in (200, 204)
        self._safe_emit(self.configUpdated, processor_id, config_text, success)
        if isinstance(resp, dict):
            return resp
        return {"status": "ok" if success else "error", "response": resp}

    @staticmethod
    def _extract_spikespy_streamer_id(procs: List[Dict[str, Any]]) -> Optional[int]:
        """Extract the SpikeSpy Streamer processor ID from a processor list."""
        for p in procs:
            if not isinstance(p, dict):
                continue
            p_name = str(p.get("name", "")).lower()
            p_type = str(p.get("type", "")).lower()
            if "spikespy" in p_name or "spikespy" in p_type:
                return p.get("id")
        return None

    def find_spikespy_streamer_processor(self) -> Optional[int]:
        """Find the SpikeSpy Streamer processor ID in the Open Ephys signal chain.

        Returns:
            Processor ID integer if found, None otherwise.
        """
        procs = self.get_processors()
        return self._extract_spikespy_streamer_id(procs)

    def ping_processor(self, processor_id: int) -> tuple[bool, Dict[str, Any]]:
        """Send a heartbeat ping to a specific processor via its config endpoint."""
        code, resp = self._http_request(
            "PUT",
            f"/api/processors/{processor_id}/config",
            {"text": json.dumps({"command": "ping", "client": "SpikeSpy"})},
            timeout_override=0.5,
        )
        success = code in (200, 204)
        return success, resp if isinstance(resp, dict) else {"response": resp}

    @Slot(dict)
    def sync_unit_annotation(self, annotation_info: Dict[str, Any]) -> bool:
        """Slot to synchronize a unit annotation event to Open Ephys.

        Compatible with APTrack / SpikeSpy event parsing schema.
        Payload format sent to Open Ephys MessageCenter / processor:
        {
            "source": "SpikeSpy",
            "type": "unit_annotation",
            "spikeGroup": unit_id_or_name,
            "stimno": stimno,
            "spikeSampleLatency": latency_samples,
            "latency_ms": latency_ms,
            "fibre_type": fibre_type
        }

        Also sends to target_processor_id if set.
        """
        unit = annotation_info.get("unit", annotation_info.get("unit_id", 0))
        stimno = annotation_info.get("stimno", 0)
        latency_samples = annotation_info.get(
            "latency_samples",
            annotation_info.get("latency", 0),
        )
        latency_ms = annotation_info.get("latency_ms", 0.0)
        fibre_type = annotation_info.get("fibre_type", "")
        channel = annotation_info.get("channel", "")
        neighbor_channels = annotation_info.get("neighbor_channels", [])

        payload = {
            "source": "SpikeSpy",
            "type": "unit_annotation",
            "spikeGroup": unit,
            "stimno": stimno,
            "spikeSampleLatency": latency_samples,
            "latency_ms": latency_ms,
            "fibre_type": fibre_type,
            "channel": channel,
            "neighbor_channels": neighbor_channels,
        }
        msg = json.dumps(payload)
        logger.info("Syncing unit annotation to Open Ephys: %s", msg)

        # 1. Broadcast via MessageCenter
        ok = self.send_message(msg)

        # 2. If a specific processor target is configured (e.g. SpikeSpyStreamer or APTrack), forward config
        if self.target_processor_id is not None:
            self.send_processor_config(self.target_processor_id, msg)

        return ok

    def sync_unit_annotation_async(self, annotation_info: Dict[str, Any]) -> None:
        """Queue a unit annotation to be sent on a background worker thread without blocking the GUI."""
        if (time.monotonic() - self._last_failure_ts) < self._failure_backoff_s:
            return
        with self._async_lock:
            self._async_queue.append(dict(annotation_info))
            if not self._async_worker_running:
                self._async_worker_running = True
                t = threading.Thread(
                    target=self._drain_async_annotations,
                    name="SpikeSpy-OEHttpSync",
                    daemon=True,
                )
                t.start()

    def _drain_async_annotations(self) -> None:
        while True:
            with self._async_lock:
                if not self._async_queue:
                    self._async_worker_running = False
                    return
                # Coalesce bursts to the latest queued annotation per unit
                info = self._async_queue.popleft()
            if (time.monotonic() - self._last_failure_ts) < self._failure_backoff_s:
                with self._async_lock:
                    self._async_queue.clear()
                    self._async_worker_running = False
                return
            try:
                self.sync_unit_annotation(info)
            except Exception:
                pass

    def poll_status_async(self, discover_streamer: bool = False) -> None:
        """Poll Open Ephys status in a single non-overlapping background thread.

        Honors `_failure_backoff_s` after recent failures and prevents overlapping polls.
        When connected and `discover_streamer=True`, also discovers the SpikeSpy Streamer
        processor ID and emits `streamerDiscovered`.
        """
        if (
            self._last_failure_ts > 0.0
            and (time.monotonic() - self._last_failure_ts) < self._failure_backoff_s
        ):
            return
        with self._poll_lock:
            if self._poll_in_flight:
                return
            self._poll_in_flight = True

        def _run_poll() -> None:
            try:
                status = self.get_status()
                if discover_streamer and status != "DISCONNECTED":
                    found_id = self.find_spikespy_streamer_processor()
                    self._safe_emit(self.streamerDiscovered, found_id)
            except Exception:
                logger.debug("Async status poll failed", exc_info=True)
            finally:
                with self._poll_lock:
                    self._poll_in_flight = False

        t = threading.Thread(
            target=_run_poll,
            name="SpikeSpy-OEPoll",
            daemon=True,
        )
        t.start()

    def query_processors_async(self) -> None:
        """Query active Open Ephys processors in a background thread.

        Emits `processorsQueried(procs)` on completion (empty list if unreachable/none),
        and also emits `streamerDiscovered(found_id)` if a SpikeSpy Streamer is found.
        """

        def _run_query() -> None:
            try:
                procs = self.get_processors()
                self._safe_emit(self.processorsQueried, procs)
                found_id = self._extract_spikespy_streamer_id(procs)
                if found_id is not None:
                    self._safe_emit(self.streamerDiscovered, found_id)
            except Exception:
                logger.debug("Async processor query failed", exc_info=True)
                self._safe_emit(self.processorsQueried, [])

        t = threading.Thread(
            target=_run_query,
            name="SpikeSpy-OEQueryProcs",
            daemon=True,
        )
        t.start()

    def set_status_async(self, mode: str) -> None:
        """Set Open Ephys acquisition mode in a background thread.

        Emits `statusChangeCompleted(mode.upper(), ok)` when finished.
        """
        mode_upper = mode.upper()

        def _run_set_status() -> None:
            ok = False
            try:
                ok = self.set_status(mode_upper)
            except Exception:
                logger.debug("Async set_status failed", exc_info=True)
            self._safe_emit(self.statusChangeCompleted, mode_upper, ok)

        t = threading.Thread(
            target=_run_set_status,
            name="SpikeSpy-OESetStatus",
            daemon=True,
        )
        t.start()

    def send_message_async(self, text: str) -> None:
        """Send a broadcast message via Open Ephys MessageCenter in a background thread."""

        def _run_send_message() -> None:
            try:
                self.send_message(text)
            except Exception:
                logger.debug("Async send_message failed", exc_info=True)

        t = threading.Thread(
            target=_run_send_message,
            name="SpikeSpy-OESendMessage",
            daemon=True,
        )
        t.start()

