from __future__ import annotations

import numpy as np
import pytest

from robot_voice.audio import SAMPLE_RATE
from robot_voice.ears import (
    MicArray,
    Noise,
    PassthroughEars,
    Room,
    RoomEars,
    Scene,
    Source,
    add_noise,
    image_sources,
    make_ears,
)


def synthetic_burst(seconds: float = 0.5, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(seconds * SAMPLE_RATE)) * 0.1).astype(np.float32)


def test_passthrough_repeats_in_memory_signal_for_each_mic() -> None:
    burst = synthetic_burst()
    scene = Scene(sources=(Source(burst, (2.0, 0.0, 1.5)),), tail_s=0.0)
    pcm = PassthroughEars().render(scene)
    assert pcm.shape == (4, len(burst))
    for channel in pcm:
        np.testing.assert_allclose(channel, burst, atol=1e-6)


def test_room_renderer_applies_distance_attenuation() -> None:
    burst = synthetic_burst()
    mono = MicArray(layout="mono", position=(0.0, 0.0, 1.5))
    ears = RoomEars()
    near = ears.render(Scene(sources=(Source(burst, (1.0, 0.0, 1.5)),), array=mono, room=None))
    far = ears.render(Scene(sources=(Source(burst, (2.0, 0.0, 1.5)),), array=mono, room=None))
    assert np.sqrt(np.mean(near**2)) > np.sqrt(np.mean(far**2))


def test_image_sources_has_direct_path_and_six_first_order_reflections() -> None:
    room = Room(size_m=(4.0, 3.0, 2.5), max_order=1, origin=(0.0, 0.0, 0.0))
    points, bounces = image_sources(room, (1.0, 1.0, 1.0))
    assert len(points) == 7
    assert list(bounces) == [0, 1, 1, 1, 1, 1, 1]


def test_source_outside_room_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside the room"):
        image_sources(Room(origin=(0.0, 0.0, 0.0)), (9.0, 1.0, 1.0))


def test_microphone_array_rotates_in_synthetic_world() -> None:
    array = MicArray(position=(1.0, 2.0, 0.4), yaw_deg=90.0, spacing_m=0.1)
    front, left, rear, right = array.mic_positions()
    np.testing.assert_allclose(front, (1.0, 2.05, 0.4), atol=1e-9)
    np.testing.assert_allclose(left, (0.95, 2.0, 0.4), atol=1e-9)
    np.testing.assert_allclose(rear, (1.0, 1.95, 0.4), atol=1e-9)
    np.testing.assert_allclose(right, (1.05, 2.0, 0.4), atol=1e-9)


def test_synthetic_noise_is_repeatable_and_bounded() -> None:
    silence = np.zeros((4, SAMPLE_RATE), np.float32)
    noise = Noise(ambient_dbfs=-40.0, seed=3)
    first = add_noise(silence, noise)
    second = add_noise(silence, noise)
    np.testing.assert_array_equal(first, second)
    assert np.max(np.abs(first)) <= 1.0


def test_only_local_acoustic_backends_are_available() -> None:
    assert make_ears("room").name == "room"
    assert make_ears("passthrough").name == "passthrough"
    with pytest.raises(ValueError, match="unknown ears backend"):
        make_ears("remote")
