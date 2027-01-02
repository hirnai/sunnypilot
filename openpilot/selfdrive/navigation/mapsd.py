#!/usr/bin/env python3
from concurrent.futures import Future, ThreadPoolExecutor
import time

import numpy as np

import openpilot.cereal.messaging as messaging
from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import SIZE, MapRenderer, RouteOverlay
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.route_cache import RouteRequest, route_update
from openpilot.selfdrive.navigation.route_profile import route_id
from openpilot.selfdrive.navigation.tiles import RemoteTiles

RETRY_SECONDS = 10


class MapsD:
  def __init__(self):
    self.renderer = None
    self.tracker = None
    self.overlay = None
    self.prefetch_future: Future | None = None
    self.route_id = None
    self.prepared = {}
    self.prefetcher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mapsd-prefetch")
    self.retry_at = 0.0
    self._reopen = False

  def update(self, sm) -> tuple[np.ndarray, int]:
    """The map frame for the latest messages: black with a zero timestamp without a usable map, never stale."""
    changed, route = route_update(sm, self.route_id)
    if changed:
      if isinstance(route, RouteRequest):
        self.tracker = route.load()
      else:
        self.tracker = RouteTracker(np.asarray(route)) if route is not None and len(route) >= 2 else None
      self.overlay = RouteOverlay(self.tracker.route) if self.tracker is not None else None
      self.route_id = route_id(self.tracker.route) if self.tracker is not None else None
    now = time.monotonic()
    source = latest_gps_source(sm)
    try:
      if self.tracker is not None and source is not None:
        gps = sm[source]
        pose = self.tracker.snap(gps.longitude, gps.latitude)
        self._update_prefetch(pose, now)
        if self.renderer is not None and self.prepared.keys() >= set(self.renderer.view_tiles(*pose[:2])):
          image, valid = self.renderer.render(*pose, self.overlay, prepared=self.prepared)
          if valid:
            return image, sm.logMonoTime[source]
    except Exception:
      cloudlog.exception('mapsd.render_failed')
      self._discard_renderer()
      self.retry_at = now + RETRY_SECONDS
    return np.zeros((SIZE, SIZE), dtype=np.uint8), 0

  def _update_prefetch(self, pose, now):
    if self.prefetch_future is not None:
      if not self.prefetch_future.done():
        return
      future, self.prefetch_future = self.prefetch_future, None
      try:
        self.renderer, self.prepared = future.result()
        self._reopen = False
      except Exception:
        cloudlog.exception("mapsd.prefetch_failed")
        self.retry_at = now + RETRY_SECONDS
        # Keep rendering decoded roads while the next archive connection backs off.
        self._reopen = True
    if now < self.retry_at:
      return
    # Fetch the first visible frame immediately. Then keep at least 200 m of
    # headroom and refill to 400 m so tile boundaries do not trigger blank frames.
    if self.renderer is None or self._reopen or not self.prepared.keys() >= set(self.renderer.view_tiles(*pose[:2], margin_m=200)):
      renderer = None if self._reopen else self.renderer
      self.prefetch_future = self.prefetcher.submit(self._prepare_renderer, renderer, pose)

  @staticmethod
  def _prepare_renderer(renderer, pose):
    initial = renderer is None
    if initial:
      renderer = MapRenderer(PMTiles(RemoteTiles()))
    try:
      return renderer, renderer.prepare_view(*pose[:2], margin_m=0 if initial else 400)
    except Exception:
      renderer.archive.close()
      raise

  def _discard_renderer(self):
    if self.prefetch_future is not None:
      self.prefetch_future.add_done_callback(self._close_pending)
      self.prefetch_future = None
    elif self.renderer is not None and not self._reopen:
      self.renderer.archive.close()
    self.renderer = None
    self.prepared = {}
    self._reopen = False

  @staticmethod
  def _close_pending(future):
    if not future.exception():
      future.result()[0].archive.close()

  def close(self):
    self._discard_renderer()
    self.prefetcher.shutdown(wait=False)


def main():
  rk = Ratekeeper(20.0)
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'navRoute', 'navInstruction'])
  server = VisionIpcServer('mapsd')
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_MAP, 4, SIZE, SIZE, SIZE * SIZE, SIZE, SIZE * SIZE)
  server.start_listener()
  mapsd = MapsD()
  try:
    while True:
      sm.update(0)
      image, timestamp = mapsd.update(sm)
      server.send(VisionStreamType.VISION_STREAM_MAP, image.tobytes(), rk.frame, timestamp, time.monotonic_ns())
      rk.keep_time()
  finally:
    mapsd.close()


if __name__ == '__main__':
  main()
