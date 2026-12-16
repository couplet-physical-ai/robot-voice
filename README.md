# robot-voice

Simulation research utilities for synthetic room acoustics and deterministic text-to-intent parsing.

![CI](https://github.com/couplet-physical-ai/robot-voice/actions/workflows/ci.yml/badge.svg) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)

Created at [Exowatt](https://exowatt.com).

**Deliberately narrow, simulation-only export.** This package includes an in-memory room-acoustics renderer and a grammar that returns inert `Intent` values. It does not perform speech recognition or synthesis, read or play audio, use a live microphone, connect to a simulator, or contain any robot adapter or command executor. Motion-like intent values are data only; nothing in this package can control hardware. No voice recordings, generated clips, voice models, browser assets, or third-party code are included.

## Quick start

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```console
uv sync
uv run pytest -q
```

```python
from robot_voice.intent import IntentParser

intent = IntentParser().parse("walk forward two meters", confidence=0.9)
print(intent.to_dict())  # inert parsed data; it does not issue a command
```

The acoustic model accepts NumPy arrays in memory and renders synthetic room effects for one or more simulated microphone positions. It never opens an audio device or file.

## Configuration

Configure `IntentParser` with `RobotNames`, a confidence threshold, or a name requirement. Its default examples include Go2-flavoured wake-word spellings such as “Go2,” “Go 2,” “Go two,” and “Go to”; these are configurable text labels, not a robot integration or endorsement. Configure a simulated acoustic scene with `MicArray`, `Room`, `Noise`, and `Source`. The only runtime dependency is NumPy; no model downloads or external services are needed.

## License and contributing

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions must be DCO-signed (`git commit -s`); see [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues through [private vulnerability reporting](https://github.com/couplet-physical-ai/robot-voice/security/advisories/new).
