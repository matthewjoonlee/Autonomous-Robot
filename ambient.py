"""Ambient background sounds for the manual course (Week 9 slides, Final Requirements 5.6).

Requirements it covers:
  * plays continuously during the manual course, a different sound every 1-5 s
  * at least 5 different sounds, the next one and the next time chosen at random
  * never blocks: call update(now) from the drive loop; it only checks the clock
  * the PS5 controller can pause and restart it (toggle), and change the volume
  * never cuts off an important status cue: hold(seconds) keeps it quiet

Sounds: every .wav / .mp3 in sounds/ambient/ (drop your character's own sounds there).
If that folder has fewer than 5, the Christmas sounds are generated into it (sleigh
bells, music-box carols, church bells, fire, twinkling lights, unwrapping), plus
"Ho ho ho!" / "Merry Christmas!" in the robot's voice where Festival is installed (Pi).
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
# Theme: Christmas (the robot is wrapped like a present). Sleigh bells, church bells,
# music-box carols (all public domain), a crackling fire, twinkling lights and
# presents being unwrapped, all synthesized here. On the Pi, Festival (the robot's
# announcement voice) also says "Ho ho ho!" and "Merry Christmas!".

_rng = np.random.default_rng(7)     # fixed seed: the same sounds every time


def _t(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _silence(seconds):
    return np.zeros(int(seconds * RATE))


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


NOTE = {"D4": 293.7, "G4": 392.0, "C5": 523.3, "D5": 587.3, "E5": 659.3, "F5": 698.5,
        "G5": 784.0, "A5": 880.0, "B5": 987.8, "C6": 1046.5, "D6": 1174.7, "E6": 1318.5,
        "G6": 1568.0}


def _melody(notes, beat_s):
    """Music box tune: [(note, beats)], one note after another."""
    pieces, start = [], 0.0
    for name, beats in notes:
        if name:
            pieces.append((start, 0.6 * _music_box(NOTE[name], min(0.6, beats * beat_s + 0.15))))
        start += beats * beat_s
    return _place(start + 0.35, pieces)


def sleigh_bells():
    """A short shake: many small jingle bells, slightly out of step."""
    hits = []
    for shake in (0.0, 0.22, 0.44):
        for _ in range(7):
            freq = _rng.uniform(2600, 4200)
            hits.append((shake + _rng.uniform(0, 0.06), 0.3 * _bell(freq, 0.3, decay=14.0)))
        hits.append((shake, 0.25 * _noise(0.08, 5000, 12000) * np.exp(-40 * _t(0.08))))
    return _place(0.8, hits)


def unwrapping():
    """A present being unwrapped: a burst of paper crackles."""
    pieces = []
    for _ in range(45):
        length = _rng.uniform(0.004, 0.02)
        crack = _noise(length, 1500, 9000) * np.exp(-200 * _t(length))
        pieces.append((_rng.uniform(0, 0.5) ** 1.3, _rng.uniform(0.2, 0.9) * crack))
    return _place(0.6, pieces)


def jingle_bells():
    """Music box: "Jingle bells, jingle bells, jingle all the way" (public domain)."""
    return _melody([("E5", 1), ("E5", 1), ("E5", 2), ("E5", 1), ("E5", 1), ("E5", 2),
                    ("E5", 1), ("G5", 1), ("C5", 1.5), ("D5", 0.5), ("E5", 3)], 0.14)


def deck_the_halls():
    """Music box: "Deck the halls with boughs of holly" (public domain)."""
    return _melody([("D6", 1.5), ("C6", 0.5), ("B5", 1), ("A5", 1), ("G5", 1), ("A5", 1),
                    ("B5", 1), ("G5", 1.5)], 0.17)


def joy_to_the_world():
    """Music box: "Joy to the world", the descending scale (public domain)."""
    return _melody([("C6", 1), ("B5", 0.75), ("A5", 0.25), ("G5", 1.5), ("F5", 0.5),
                    ("E5", 1), ("D5", 1), ("C5", 1.5)], 0.22)


def we_wish_you():
    """Music box: "We wish you a merry Christmas" (public domain)."""
    return _melody([("C5", 1), ("F5", 1), ("F5", 0.5), ("G5", 0.5), ("F5", 0.5), ("E5", 0.5),
                    ("D5", 1), ("D5", 1.5)], 0.2)


def church_bells():
    """Two big church bells: ding... dong."""
    return _place(1.6, [(0, 0.6 * _bell(NOTE["G4"], 1.4, decay=2.5)),
                        (0.45, 0.6 * _bell(NOTE["D4"], 1.15, decay=2.5))])


def fireplace():
    """A crackling fire: low rumble with pops."""
    rumble = 0.25 * _noise(1.0, 60, 400) * np.clip(np.minimum(_t(1.0) / 0.1, (1.0 - _t(1.0)) / 0.2), 0, 1)
    pops = []
    for _ in range(14):
        length = _rng.uniform(0.005, 0.03)
        pops.append((_rng.uniform(0, 0.9), _rng.uniform(0.3, 1.0) * _noise(length, 800, 6000) * np.exp(-150 * _t(length))))
    return _place(1.0, [(0, rumble)] + pops)


def twinkle_lights():
    """Christmas lights twinkling: a quick run of tiny bells."""
    freqs = [NOTE[n] * 2 for n in ("C5", "E5", "G5", "C6", "E6", "G6")]
    return _place(0.8, [(i * 0.05, 0.35 * _bell(f, 0.4, decay=10.0)) for i, f in enumerate(freqs)])


GENERATED = {
    "sleigh_bells": sleigh_bells,
    "jingle_bells": jingle_bells,
    "deck_the_halls": deck_the_halls,
    "joy_to_the_world": joy_to_the_world,
    "we_wish_you": we_wish_you,
    "church_bells": church_bells,
    "fireplace": fireplace,
    "twinkle_lights": twinkle_lights,
    "unwrapping": unwrapping,
}

# Spoken by Festival on the Pi (no text2wave on a laptop: skipped there).
VOICE = {"ho_ho_ho": "Ho ho ho!", "merry_christmas": "Merry Christmas!"}


def render_voice(folder=FOLDER):
    """Speak the VOICE lines into folder with text2wave, if it is installed and they are missing."""
    import shutil
    import subprocess
    if shutil.which("text2wave") is None:
        return
    for name, text in VOICE.items():
        path = Path(folder) / f"{name}.wav"
        if not path.exists():
            subprocess.run(["text2wave", "-scale", "2.0", "-o", str(path)], input=text + "\n",
                           text=True, capture_output=True)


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
    """The ambient sound files: generated if there are fewer than 5, plus the voice lines (Pi)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".wav", ".mp3"))
    if len(files) < MIN_SOUNDS:
        generate(folder)
    if any(not (folder / f"{n}.wav").exists() for n in VOICE):
        render_voice(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".wav", ".mp3"))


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
