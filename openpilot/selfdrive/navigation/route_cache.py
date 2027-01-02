"""One atomic, volatile geometry snapshot for subscribers that missed navRoute."""
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from openpilot.common.hardware.hw import Paths
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.route_profile import route_id


def snapshot_path() -> Path:
  return Path(Paths.shm_path()) / ("nav-route" + os.environ.get("OPENPILOT_PREFIX", ""))


def save_route(points: np.ndarray | None):
  path = snapshot_path()
  if points is None:
    path.unlink(missing_ok=True)
    return
  with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
    try:
      tmp.write(np.asarray(points, dtype=np.float32).tobytes())
      tmp.close()
      os.replace(tmp.name, path)
    finally:
      Path(tmp.name).unlink(missing_ok=True)


@dataclass(frozen=True)
class RouteRequest:
  key: str
  message: object | None

  def load(self) -> RouteTracker | None:
    """Verify geometry before use. A reroute may have replaced the snapshot."""
    try:
      points = np.frombuffer(snapshot_path().read_bytes(), dtype=np.float32).reshape(-1, 2)
      if len(points) >= 2 and route_id(points) == self.key:
        return RouteTracker(points)
    except (OSError, ValueError):
      pass
    # Replay and remote consumers may only have the published message.
    if self.message is not None and self.message.routeId == self.key:
      points = np.array([(c.longitude, c.latitude) for c in self.message.coordinates], dtype=np.float64)
      if len(points) >= 2 and route_id(points) == self.key:
        return RouteTracker(points)
    return None


def route_update(sm, current_id: str | None):
  """Capture immutable message readers only on a change. Never pass SubMaster to a worker."""
  if sm.updated.get("navRoute") and (not sm.valid["navRoute"] or not len(sm["navRoute"].coordinates)):
    return True, None
  if sm.updated.get("navInstruction"):
    expected = sm["navInstruction"].routeId if sm.valid["navInstruction"] else ""
  elif sm.updated.get("navRoute"):
    message = sm["navRoute"]
    expected = getattr(message, "routeId", "")
    if not expected:  # legacy navRoute recordings
      return True, [(c.longitude, c.latitude) for c in message.coordinates]
  else:
    return False, None
  if not expected:
    return current_id is not None, None
  if expected == current_id:
    return False, None
  message = sm["navRoute"] if sm.valid.get("navRoute") else None
  return True, RouteRequest(expected, message)
