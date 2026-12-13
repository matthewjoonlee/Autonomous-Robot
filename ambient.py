"""Ambient background sounds for the manual course (Week 9 slides, Final Requirements 5.6).

Requirements it covers:
  * plays continuously during the manual course, a different sound every 1-5 s
  * at least 5 different sounds, the next one and the next time chosen at random
  * never blocks: call update(now) from the drive loop; it only checks the clock
  * the PS5 controller can pause and restart it (toggle), and change the volume
  * never cuts off an important status cue: hold(seconds) keeps it quiet

Sounds: every .wav / .mp3 in sounds/ambient/ (drop your character's own sounds there).
If that folder has fewer than 5, the gift-wrapped robot's sounds are generated into it
(sleigh bells, wrapping paper, ribbon pop, music box, sparkle, "hmm?", ta-da).
Regenerate them: python ambient.py
"""

from pathlib import Path
import random
import wave

import numpy as np

FOLDER = Path(__file__).resolve().parent / "sounds" / "ambient"
RATE = 44100
MIN_SOUNDS = 5


# ------------------------------------------------------------------ generated sounds
# Theme: the robot is a wrapped present. Bells, a music box, wrapping paper and a
# curious "hmm?" from inside the box. All synthesized here (no downloaded clips).

_rng = np.random.default_rng(7)     # fixed seed: the same sounds every time


def _t(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _silence(seconds):
    return np.zeros(int(seconds * RATE))


def _tone(freqs, seconds):
    """A tone gliding through freqs (Hz), with soft attack and release."""
    t = _t(seconds)
    f = np.interp(t, np.linspace(0, seconds, len(freqs)), freqs)
    envelope = np.clip(np.minimum(t / 0.01, (seconds - t) / 0.04), 0, 1)
    return np.sin(2 * np.pi * np.cumsum(f) / RATE) * envelope


def _bell(freq, seconds, decay=6.0, partials=((1, 1.0), (2.76, 0.5), (5.4, 0.25), (8.9, 0.12))):
    """A struck bell: inharmonic partials, each fading (higher ones faster)."""
    t = _t(seconds)
    out = sum(a * np.sin(2 * np.pi * freq * r * t) * np.exp(-decay * r ** 0.5 * t) for r, a in partials)
    return out * np.clip(t / 0.002, 0, 1)


def _music_box(freq, seconds):
    """A music-box note: bright pluck with a quick fade."""
    return _bell(freq, seconds, decay=5.0, partials=((1, 1.0), (2, 0.35), (3, 0.15), (4.2, 0.08)))


def _noise(seconds, low, high):
    """Band-limited noise (Hz range)."""
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(_rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / RATE)
    spectrum[(f < low) | (f > high)] = 0
    out = np.fft.irfft(spectrum, n)
    return out / (np.abs(out).max() + 1e-9)


def _place(total_s, pieces):
    """Mix (start_s, samples) pieces into one clip."""
    out = _silence(total_s)
    for start, piece in pieces:
        i = int(start * RATE)
        piece = piece[: len(out) - i]
        out[i:i + len(piece)] += piece
    return out


NOTE = {"C5": 523.3, "D5": 587.3, "E5": 659.3, "F5": 698.5, "G5": 784.0, "A5": 880.0,
        "B5": 987.8, "C6": 1046.5, "D6": 1174.7, "E6": 1318.5, "G6": 1568.0}


def sleigh_bells():
    """A short shake: many small jingle bells, slightly out of step."""
    hits = []
    for shake in (0.0, 0.22, 0.44):
        for _ in range(7):
            freq = _rng.uniform(2600, 4200)
            hits.append((shake + _rng.uniform(0, 0.06), 0.3 * _bell(freq, 0.3, decay=14.0)))
        hits.append((shake, 0.25 * _noise(0.08, 5000, 12000) * np.exp(-40 * _t(0.08))))
    return _place(0.8, hits)


def paper_crinkle():
    """Wrapping paper being peeked under: a burst of tiny crackles."""
    pieces = []
    for _ in range(45):
        length = _rng.uniform(0.004, 0.02)
        crack = _noise(length, 1500, 9000) * np.exp(-200 * _t(length))
        pieces.append((_rng.uniform(0, 0.5) ** 1.3, _rng.uniform(0.2, 0.9) * crack))
    return _place(0.6, pieces)


def ribbon_pop():
    """A bow coming loose: a soft pop with a little boing."""
    pop = _noise(0.03, 200, 3000) * np.exp(-120 * _t(0.03))
    boing = 0.5 * _tone([500, 900, 700], 0.18) * np.exp(-8 * _t(0.18))
    return _place(0.3, [(0, pop), (0.02, boing)])


def music_box_jingle():
    """Music box: the opening of Jingle Bells (public domain), E E E, E E E."""
    notes = [("E5", 0.0), ("E5", 0.16), ("E5", 0.32), ("E5", 0.56), ("E5", 0.72), ("E5", 0.88)]
    return _place(1.15, [(start, 0.6 * _music_box(NOTE[n], 0.27)) for n, start in notes])


def music_box_deck():
    """Music box: the opening of Deck the Halls (public domain), descending."""
    notes = [("D6", 0.0), ("C6", 0.24), ("B5", 0.40), ("A5", 0.56), ("G5", 0.80)]
    return _place(1.1, [(start, 0.6 * _music_box(NOTE[n], 0.3)) for n, start in notes])


def sparkle():
    """A twinkle running up, like a bow catching the light."""
    freqs = [NOTE[n] * 2 for n in ("C5", "E5", "G5", "C6", "E6", "G6")]
    return _place(0.8, [(i * 0.05, 0.35 * _bell(f, 0.4, decay=10.0)) for i, f in enumerate(freqs)])


def curious_hmm():
    """A muffled "hmm?" from inside the box: low hum rising at the end."""
    t = _t(0.45)
    f = np.interp(t, [0, 0.25, 0.45], [260, 240, 380]) * (1 + 0.02 * np.sin(2 * np.pi * 6 * t))
    phase = 2 * np.pi * np.cumsum(f) / RATE
    hum = np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)
    envelope = np.clip(np.minimum(t / 0.05, (0.45 - t) / 0.08), 0, 1)
    return 0.6 * hum * envelope


def ta_da():
    """A happy two-chime "ta-da!", as if it can't wait to be opened."""
    first = 0.5 * _bell(NOTE["G5"], 0.2, decay=12.0)
    chord = sum(0.3 * _bell(NOTE[n], 0.7, decay=4.0) for n in ("C6", "E6", "G6"))
    return _place(0.95, [(0, first), (0.15, chord)])


GENERATED = {
    "sleigh_bells": sleigh_bells,
    "paper_crinkle": paper_crinkle,
    "ribbon_pop": ribbon_pop,
    "music_box_jingle": music_box_jingle,
    "music_box_deck": music_box_deck,
    "sparkle": sparkle,
    "curious_hmm": curious_hmm,
    "ta_da": ta_da,
}


def generate(folder=FOLDER):
    """(Re)write the generated sounds into folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, make in GENERATED.items():
        _write_wav(folder / f"{name}.wav", make())


def _write_wav(path, samples, loudness=0.13, peak=0.9):
    """Every sound about equally loud (RMS), never clipping."""
    rms = np.sqrt(np.mean(samples ** 2)) + 1e-9
    samples = samples * min(loudness / rms, peak / (np.abs(samples).max() + 1e-9))
    data = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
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
        generate(folder)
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


if __name__ == "__main__":
    generate()
    for f in sound_files():
        print(f"{f.name:24} {duration_s(f):.2f} s")
