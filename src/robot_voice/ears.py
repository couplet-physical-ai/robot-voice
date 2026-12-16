"""Synthetic room acoustics for in-memory audio arrays.

All rendered scenes are mathematical simulations. This module has no microphone, audio playback, robot adapter, ASR/TTS engine, or network integration.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

import numpy as np

from .audio import SAMPLE_RATE, Samples

#: Speed of sound in air at about 20 °C, m/s.
SPEED_OF_SOUND = 343.0
#: A source closer than this is treated as this far away (no infinite gain).
MIN_DISTANCE_M = 0.1
#: Half-width, in samples, of the windowed-sinc that places an echo between
#: two samples.  Whole-sample delays would erase the arrival-time differences
#: between microphones 8 cm apart (under 4 samples at 16 kHz).
_SINC_HALF = 16

Vec3 = tuple[float, float, float]

#: Microphone offsets per layout, in units of ``spacing_m``, in the array's own
#: frame (x forward, y left, z up).  These are generic simulated-array coordinates.
LAYOUTS: dict[str, tuple[Vec3, ...]] = {
    "mono": ((0.0, 0.0, 0.0),),
    "stereo_y": ((0.0, -0.5, 0.0), (0.0, 0.5, 0.0)),
    "quad_cross": (
        (0.5, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (-0.5, 0.0, 0.0),
        (0.0, -0.5, 0.0),
    ),
}


@dataclass(frozen=True)
class MicArray:
    """A simulated microphone array: its layout, position, and orientation."""

    layout: str = "quad_cross"
    position: Vec3 = (0.0, 0.0, 0.4)
    #: Heading of the array's x axis in the world, degrees anticlockwise.
    yaw_deg: float = 0.0
    spacing_m: float = 0.08

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(
                f"unknown layout {self.layout!r}; one of {sorted(LAYOUTS)}"
            )

    def offsets(self) -> np.ndarray:
        """Microphone positions relative to the array centre, array frame, m."""
        return np.array(LAYOUTS[self.layout], dtype=np.float64) * self.spacing_m

    def mic_positions(self) -> np.ndarray:
        """World position of each microphone, shape (mics, 3)."""
        yaw = math.radians(self.yaw_deg)
        turn = np.array(
            [
                [math.cos(yaw), -math.sin(yaw), 0.0],
                [math.sin(yaw), math.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        return self.offsets() @ turn.T + np.array(self.position)


@dataclass(frozen=True)
class Source:
    """Something making sound: 16 kHz mono samples at a point in the world."""

    samples: Samples
    position: Vec3
    start_s: float = 0.0
    gain_db: float = 0.0
    label: str = "operator"


@dataclass(frozen=True)
class Room:
    """A box-shaped room.  ``absorption`` is the share of sound energy a wall
    keeps at each bounce (0 = mirror, 1 = open air); ``max_order`` is how many
    bounces are followed."""

    size_m: Vec3 = (8.0, 6.0, 2.8)
    absorption: float = 0.35
    max_order: int = 6
    #: World position of the corner the room is measured from.
    origin: Vec3 = (-2.0, -2.0, 0.0)

    def __post_init__(self) -> None:
        if not 0.0 < self.absorption <= 1.0:
            raise ValueError("absorption must be in (0, 1]")
        if self.max_order < 0 or min(self.size_m) <= 0.0:
            raise ValueError("room needs positive size and max_order >= 0")


#: Named rooms for tests and the command line: (absorption, bounces followed).
ROOMS: dict[str, Room | None] = {
    "none": None,
    "dry": Room(absorption=0.9, max_order=0),
    "office": Room(absorption=0.35, max_order=6),
    "echoey": Room(absorption=0.12, max_order=10),
}


@dataclass(frozen=True)
class Noise:
    """Noise at the microphones, in dB relative to full scale; ``None`` = off.

    ``ambient_dbfs`` is room noise (pink, different at every microphone).
    ``self_dbfs`` is a common low-frequency simulated source (a low rumble, the same
    at every microphone because it comes through the body).
    """

    ambient_dbfs: float | None = None
    self_dbfs: float | None = None
    seed: int = 0


@dataclass(frozen=True)
class Scene:
    """One moment of hearing: sources, the robot's microphones, room, noise."""

    sources: Sequence[Source]
    array: MicArray = field(default_factory=MicArray)
    room: Room | None = None
    noise: Noise = field(default_factory=Noise)
    #: Silence kept after the last source ends, for the room to ring out.
    tail_s: float = 0.5


class Ears(Protocol):
    """Anything that renders a Scene to per-microphone samples."""

    name: str

    def render(self, scene: Scene) -> np.ndarray:
        """Float32 samples in [-1, 1], shape (mics, samples), at 16 kHz."""
        ...


def _length(scene: Scene) -> int:
    ends = [s.start_s + len(s.samples) / SAMPLE_RATE for s in scene.sources]
    return int((max(ends, default=0.0) + scene.tail_s) * SAMPLE_RATE)


def _pink(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit-RMS noise whose power falls 3 dB per octave, like room noise."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    spectrum[0] = 0.0
    noise = np.fft.irfft(spectrum, n)
    return noise / (np.sqrt(np.mean(noise**2)) + 1e-12)


def _rumble(rng: np.random.Generator, n: int) -> np.ndarray:
    """Unit-RMS noise held to 80-800 Hz: fans and gear whine, roughly."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    hz = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    spectrum[(hz < 80.0) | (hz > 800.0)] = 0.0
    noise = np.fft.irfft(spectrum, n)
    return noise / (np.sqrt(np.mean(noise**2)) + 1e-12)


def add_noise(pcm: np.ndarray, noise: Noise) -> np.ndarray:
    """``pcm`` (mics, samples) with the scene's noise added, deterministically."""

    out = pcm.astype(np.float64)
    mics, n = out.shape
    if n == 0:
        return pcm.astype(np.float32)
    rng = np.random.default_rng(noise.seed)
    if noise.ambient_dbfs is not None:
        level = 10.0 ** (noise.ambient_dbfs / 20.0)
        out += np.stack([_pink(rng, n) for _ in range(mics)]) * level
    if noise.self_dbfs is not None:
        out += _rumble(rng, n) * 10.0 ** (noise.self_dbfs / 20.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


class PassthroughEars:
    """No acoustics: every microphone gets the sources as recorded."""

    name = "passthrough"

    def render(self, scene: Scene) -> np.ndarray:
        """Sources mixed at their start times, copied to every microphone."""
        mono = np.zeros(_length(scene), np.float64)
        for source in scene.sources:
            start = int(source.start_s * SAMPLE_RATE)
            gain = 10.0 ** (source.gain_db / 20.0)
            mono[start : start + len(source.samples)] += source.samples * gain
        mics = len(scene.array.offsets())
        return add_noise(np.tile(mono, (mics, 1)), scene.noise)


def image_sources(room: Room, position: Vec3) -> tuple[np.ndarray, np.ndarray]:
    """Mirror images of a source in the room's walls.

    Returns their world positions, shape (images, 3), and how many wall
    bounces each one stands for.  The first is the source itself (0 bounces).
    """

    size = np.array(room.size_m)
    local = np.array(position) - np.array(room.origin)
    if np.any(local <= 0.0) or np.any(local >= size):
        raise ValueError(f"source at {position} is outside the room")
    span = range(-room.max_order, room.max_order + 1)
    points, bounces = [], []
    for nx in span:
        for ny in span:
            for nz in span:
                for px in (0, 1):
                    for py in (0, 1):
                        for pz in (0, 1):
                            n = np.array((nx, ny, nz))
                            p = np.array((px, py, pz))
                            count = int(np.abs(2 * n - p).sum())
                            if count > room.max_order:
                                continue
                            points.append((1 - 2 * p) * local + 2 * n * size)
                            bounces.append(count)
    order = np.argsort(bounces, kind="stable")
    return (
        np.array(points)[order] + np.array(room.origin),
        np.array(bounces)[order],
    )


@lru_cache(maxsize=256)
def impulse_response(room: Room | None, source: Vec3, mic: Vec3) -> np.ndarray:
    """What a click at ``source`` sounds like at ``mic``: one spike per path.

    Each path arrives after distance / speed of sound, at 1 / distance of the
    level it has at one metre, and loses ``sqrt(1 - absorption)`` per bounce.
    Without a room there is only the direct path.  Results are cached (a
    matrix renders many recordings through the same geometry): do not modify
    the returned array.
    """

    if room is None:
        points, bounces = np.array([source], dtype=np.float64), np.array([0])
    else:
        points, bounces = image_sources(room, source)
    distance = np.linalg.norm(points - np.asarray(mic, dtype=np.float64), axis=1)
    reflect = math.sqrt(1.0 - room.absorption) if room is not None else 1.0
    gain = reflect**bounces / np.maximum(distance, MIN_DISTANCE_M)
    delay = distance / SPEED_OF_SOUND * SAMPLE_RATE
    response = np.zeros(int(delay.max()) + 2 * _SINC_HALF + 2)
    taps = np.arange(-_SINC_HALF, _SINC_HALF + 1)
    window = np.hanning(2 * _SINC_HALF + 3)[1:-1]
    for d, g in zip(delay, gain, strict=True):
        centre = int(round(d))
        kernel = np.sinc(taps - (d - centre)) * window
        at = centre + _SINC_HALF + taps
        response[at] += g * kernel
    # The kernel is centred _SINC_HALF samples late; drop that fixed offset.
    return response[_SINC_HALF:]


class RoomEars:
    """A box-shaped room by the image-source method, in numpy only."""

    name = "room"

    def render(self, scene: Scene) -> np.ndarray:
        """Each source through the room to each microphone, plus noise."""
        n = _length(scene)
        mics = scene.array.mic_positions()
        out = np.zeros((len(mics), n), np.float64)
        for source in scene.sources:
            start = int(source.start_s * SAMPLE_RATE)
            dry = source.samples.astype(np.float64) * 10.0 ** (source.gain_db / 20.0)
            for index, mic in enumerate(mics):
                response = impulse_response(
                    scene.room, tuple(source.position), tuple(map(float, mic))
                )
                size = len(dry) + len(response) - 1
                fft = 1 << (size - 1).bit_length()
                wet = np.fft.irfft(np.fft.rfft(dry, fft) * np.fft.rfft(response, fft))
                wet = wet[: min(size, n - start)]
                out[index, start : start + len(wet)] += wet
        return add_noise(out, scene.noise)


#: Backend names for ``make_ears``.
EARS = ("passthrough", "room")


def make_ears(name: str = "room") -> Ears:
    """Select one of the local synthetic acoustic backends by name."""
    if name == "passthrough":
        return PassthroughEars()
    if name == "room":
        return RoomEars()
    raise ValueError(f"unknown ears backend {name!r}")


def operator_scene(
    samples: Samples,
    distance_m: float = 1.0,
    bearing_deg: float = 0.0,
    room: str | Room | None = "office",
    noise: Noise | None = None,
    array: MicArray | None = None,
    mouth_height_m: float = 1.5,
) -> Scene:
    """A standing operator ``distance_m`` from the robot, at ``bearing_deg``
    anticlockwise from the direction the robot faces."""

    array = array or MicArray()
    heading = math.radians(array.yaw_deg + bearing_deg)
    position = (
        array.position[0] + distance_m * math.cos(heading),
        array.position[1] + distance_m * math.sin(heading),
        mouth_height_m,
    )
    return Scene(
        sources=(Source(samples, position, start_s=0.2),),
        array=array,
        room=ROOMS[room] if isinstance(room, str) else room,
        noise=noise or Noise(),
    )


def gcc_phat(a: np.ndarray, b: np.ndarray, max_lag: float, upsample: int = 16) -> float:
    """How many samples later ``a`` hears the sound than ``b`` (may be
    fractional, negative if earlier), by phase-transform cross-correlation."""

    n = 1 << (len(a) + len(b) - 1).bit_length()
    cross = np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n))
    # Whiten, but leave bins with next to no signal near zero: they hold no
    # timing, and whitened they would vote for a lag of nothing.
    size = np.abs(cross)
    cross /= size + 1e-3 * float(size.max()) + 1e-12
    corr = np.fft.irfft(cross, n * upsample)
    reach = int(math.ceil(max_lag * upsample)) + 1
    window = np.concatenate([corr[-reach:], corr[: reach + 1]])
    return (int(np.argmax(window)) - reach) / upsample


def estimate_bearing(
    pcm: np.ndarray,
    array: MicArray,
    window_s: float = 0.1,
    floor_db: float = -10.0,
) -> float | None:
    """Direction the sound comes from, in degrees anticlockwise from the way
    the robot faces; ``None`` with one microphone or nothing loud enough.

    The signal is cut into half-overlapping windows; those within
    ``floor_db`` of the loudest each vote with a least-squares fit to the
    arrival-time differences between every pair of microphones, and the
    median vote wins.  Height is ignored.
    """

    offsets = array.offsets()[:, :2]
    mics = len(offsets)
    if mics < 2 or pcm.shape[0] != mics:
        return None
    pairs = [(i, j) for i in range(mics) for j in range(i + 1, mics)]
    baselines = np.array([offsets[i] - offsets[j] for i, j in pairs])
    if np.linalg.matrix_rank(baselines) < 2:
        # Two microphones on a line only tell left from right.
        pairs = pairs[:1]
        baselines = baselines[:1]
    step = int(window_s * SAMPLE_RATE)
    hops = range(0, pcm.shape[1] - step + 1, step // 2)
    frames = [pcm[:, k : k + step] for k in hops]
    if not frames:
        return None
    levels = np.array([float(np.sqrt(np.mean(f**2))) for f in frames])
    if levels.max() <= 0.0:
        return None
    loud = levels >= levels.max() * 10.0 ** (floor_db / 20.0)
    votes = []
    for frame in (f for f, keep in zip(frames, loud, strict=True) if keep):
        lags = []
        for (i, j), baseline in zip(pairs, baselines, strict=True):
            reach = float(np.linalg.norm(baseline)) / SPEED_OF_SOUND * SAMPLE_RATE
            lags.append(gcc_phat(frame[i], frame[j], reach))
        # Microphone i hears a far source earlier by (p_i - p_j) . u / c.
        delays = -np.array(lags) / SAMPLE_RATE * SPEED_OF_SOUND
        if len(pairs) == 1:
            along = float(np.clip(delays[0] / np.linalg.norm(baselines[0]), -1, 1))
            unit = baselines[0] / np.linalg.norm(baselines[0])
            across = math.sqrt(1.0 - along**2)
            direction = along * unit + across * np.array([unit[1], -unit[0]])
        else:
            direction, *_ = np.linalg.lstsq(baselines, delays, rcond=None)
        if np.linalg.norm(direction) > 1e-6:
            votes.append(math.atan2(direction[1], direction[0]))
    if not votes:
        return None
    # Median on the circle: around the mean direction, so 179 and -179 agree.
    mean = math.atan2(np.mean(np.sin(votes)), np.mean(np.cos(votes)))
    spread = [(v - mean + math.pi) % (2 * math.pi) - math.pi for v in votes]
    return math.degrees(mean + float(np.median(spread)))


def listen_channel(pcm: np.ndarray) -> Samples:
    """Select channel zero from a synthetic rendered array."""
    return pcm[0].astype(np.float32)
