import asyncio
from typing import Any


class UploadProgressBus:
    def __init__(self):
        self._sessions: dict[str, dict[str, Any]] = {}

    def _ensure_session(self, upload_id: str) -> dict[str, Any]:
        session = self._sessions.get(upload_id)
        if session is None:
            session = {
                "queue": None,
                "backlog": [],
                "done": False,
            }
            self._sessions[upload_id] = session
        return session

    async def register(self, upload_id: str) -> asyncio.Queue:
        session = self._ensure_session(upload_id)
        queue: asyncio.Queue = asyncio.Queue()
        session["queue"] = queue
        for event in session["backlog"]:
            await queue.put(event)
        session["backlog"] = []
        return queue

    def unregister(self, upload_id: str) -> None:
        session = self._sessions.get(upload_id)
        if not session:
            return
        session["queue"] = None
        if session.get("done"):
            self._sessions.pop(upload_id, None)

    async def publish(self, upload_id: str, event: dict[str, Any]) -> None:
        session = self._ensure_session(upload_id)
        queue = session.get("queue")
        if queue is not None:
            await queue.put(event)
        else:
            session["backlog"].append(event)
        if event.get("type") in {"completed", "error"}:
            session["done"] = True
            if queue is None:
                self._sessions.pop(upload_id, None)

    def publish_threadsafe(
        self,
        upload_id: str,
        event: dict[str, Any],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        asyncio.run_coroutine_threadsafe(self.publish(upload_id, event), loop)


upload_progress_bus = UploadProgressBus()
