"""Ambient background sounds for the manual course (Week 9 slides, Final Requirements 5.6).

Requirements it covers:
  * plays continuously during the manual course, a different sound every 1-5 s
  * at least 5 different sounds, the next one and the next time chosen at random
  * never blocks: call update(now) from the drive loop; it only checks the clock
  * the PS5 controller can pause and restart it (toggle), and change the volume
  * never cuts off an important status cue: hold(seconds) keeps it quiet

Sounds: every .wav / .mp3 in sounds/ambient/ (drop your character's own sounds there).
If that folder has fewer than 5, robot chirps and beeps are generated into it first.
"""

from pathlib import Path
import random
import wave

import numpy as np

FOLDER = Path(__file__).resolve().parent / "sounds" / "ambient"
RATE = 44100
MIN_SOUNDS = 5


# ------------------------------------------------------------------ generated sounds

def _tone(freqs, seconds, rate=RATE):
    """A tone gliding through freqs (Hz), with soft attack and release."""
    n = int(seconds * rate)
    t = np.arange(n) / rate
    f = np.interp(t, np.linspace(0, seconds, len(freqs)), freqs)
    wave_ = np.sin(2 * np.pi * np.cumsum(f) / rate)
    envelope = np.minimum(1.0, np.minimum(t / 0.01, (seconds - t) / 0.04))
    return wave_ * np.clip(envelope, 0, 1)


def _silence(seconds):
    return np.zeros(int(seconds * RATE))


def _warble(base, depth, speed, seconds):
    return _tone(list(base + depth * np.sin(2 * np.pi * speed * np.linspace(0, seconds, 60))), seconds)


GENERATED = {
    "chirp_up": lambda: _tone([900, 2200], 0.18),
    "chirp_down": lambda: _tone([2000, 800], 0.22),
    "double_beep": lambda: np.concatenate([_tone([1500], 0.08), _silence(0.06), _tone([1500], 0.08)]),
    "happy_whistle": lambda: np.concatenate([_tone([1100], 0.1), _tone([1400], 0.1), _tone([1800], 0.16)]),
    "curious_boop": lambda: np.concatenate([_tone([600, 500], 0.12), _silence(0.05), _tone([700, 1300], 0.18)]),
    "trill": lambda: _warble(1600, 250, 18, 0.35),
    "scan": lambda: np.concatenate([_tone([700, 1800, 700], 0.5)]),
}


def _write_wav(path, samples, volume=0.45):
    data = (np.clip(samples, -1, 1) * volume * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(data.tobytes())


def sound_files(folder=FOLDER):
    """The ambient sound files, generating the robot sounds if there are fewer than 5."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".wav", ".mp3"))
    if len(files) < MIN_SOUNDS:
        for name, make in GENERATED.items():
            path = folder / f"{name}.wav"
            if not path.exists():
                _write_wav(path, make())
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".wav", ".mp3"))
    return files


def duration_s(path):
    try:
        with wave.open(str(path)) as f:
            return f.getnframes() / f.getframerate()
    except Exception:
        return 1.0


# ------------------------------------------------------------------ player

class AmbientSound:
    """Random background sounds on a timer. update(now) from the main loop; never sleeps."""

    def __init__(self, sound, files=None, gap_s=(1.0, 5.0), enabled=True, rng=None):
        self.sound = sound                      # USB_SoundController (play_audio, stop_sound, set_volume)
        self.files = [str(f) for f in (files if files is not None else sound_files())]
        if len(self.files) < MIN_SOUNDS:
            raise ValueError(f"need at least {MIN_SOUNDS} ambient sounds, found {len(self.files)}")
        self.durations = {f: duration_s(f) for f in self.files}
        self.gap_s = gap_s
        self.enabled = enabled
        self.rng = rng or random.Random()
        self.next_t = None          # when the next sound starts
        self.quiet_until = 0.0      # a status cue is playing: wait
        self.last = None
        self.played = []            # (time, file), for checking

    def update(self, now):
        """Play the next sound if it is due. Returns the file played, or None."""
        if not self.enabled:
            return None
        if self.next_t is None:
            self.next_t = now + self.rng.uniform(*self.gap_s)
            return None
        if now < self.next_t or now < self.quiet_until:
            return None
        choices = [f for f in self.files if f != self.last]      # a DIFFERENT sound each time
        path = self.rng.choice(choices)
        self.sound.play_audio(path)
        self.last = path
        self.played.append((now, path))
        # Next start: 1-5 s after this one starts, but never before it has finished.
        self.next_t = now + max(self.durations[path] + 0.2, self.rng.uniform(*self.gap_s))
        return path

    def toggle(self, now):
        """Pause / restart (PS5 button). Returns the new state."""
        self.enabled = not self.enabled
        if self.enabled:
            self.next_t = now + 0.5          # a sound soon, so you can hear it's back on
        else:
            self.sound.stop_sound()
            self.next_t = None
        return self.enabled

    def hold(self, now, seconds):
        """Keep quiet while a status cue plays (call when you play one)."""
        self.quiet_until = max(self.quiet_until, now + seconds)
        if self.next_t is not None:
            self.next_t = max(self.next_t, self.quiet_until)
