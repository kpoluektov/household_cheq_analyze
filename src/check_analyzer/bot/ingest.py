import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from check_analyzer.storage.s3 import S3Store

logger = logging.getLogger(__name__)

SERIES_WINDOW_SEC = 120.0


@dataclass
class ReceivedPhoto:
    s3_key: str
    received_at: float


@dataclass
class Series:
    series_id: str
    owner_id: int
    source_chat_id: int
    photos: list[ReceivedPhoto] = field(default_factory=list)
    close_task: asyncio.Task | None = None


OnSeriesClose = Callable[[Series], Awaitable[None]]


class SeriesBuffer:
    """
    Per-owner_id photo buffer with timer-based auto-close.
    A series = multiple photos from one owner_id arriving within window_sec of each other.
    Photos go to S3 immediately; nothing is kept on local disk.
    """

    def __init__(
        self,
        s3: S3Store,
        on_close: OnSeriesClose,
        window_sec: float = SERIES_WINDOW_SEC,
    ) -> None:
        self._s3 = s3
        self._on_close = on_close
        self._window_sec = window_sec
        self._series: dict[int, Series] = {}
        self._lock = asyncio.Lock()

    async def add_photo(
        self,
        owner_id: int,
        source_chat_id: int,
        tmp_file: Path,
    ) -> Series:
        photo_uuid = uuid.uuid4().hex

        async with self._lock:
            series = self._series.get(owner_id)
            if series is None:
                series = Series(
                    series_id=uuid.uuid4().hex,
                    owner_id=owner_id,
                    source_chat_id=source_chat_id,
                )
                self._series[owner_id] = series
            key = self._s3.image_key(owner_id, series.series_id, photo_uuid)
            photo = ReceivedPhoto(s3_key=key, received_at=time.monotonic())
            series.photos.append(photo)
            self._reset_timer(series)
            snapshot_series_id = series.series_id

        try:
            await asyncio.to_thread(self._s3.upload_image, tmp_file, key)
        except Exception:
            logger.exception("s3 upload failed for key=%s", key)
            # Rollback: remove the placeholder from the series if it is still current.
            async with self._lock:
                current = self._series.get(owner_id)
                if current is not None and current.series_id == snapshot_series_id:
                    try:
                        current.photos.remove(photo)
                    except ValueError:
                        pass
            raise
        finally:
            tmp_file.unlink(missing_ok=True)

        return series

    async def close_now(self, owner_id: int) -> Series | None:
        async with self._lock:
            series = self._series.pop(owner_id, None)
            if series is None:
                return None
            if series.close_task is not None:
                series.close_task.cancel()
        await self._on_close(series)
        return series

    def _reset_timer(self, series: Series) -> None:
        if series.close_task is not None:
            series.close_task.cancel()
        series.close_task = asyncio.create_task(self._delayed_close(series))

    async def _delayed_close(self, series: Series) -> None:
        try:
            await asyncio.sleep(self._window_sec)
        except asyncio.CancelledError:
            return
        async with self._lock:
            current = self._series.get(series.owner_id)
            if current is not series:
                return
            self._series.pop(series.owner_id, None)
        await self._on_close(series)
