import random
import tempfile
import unittest

from ambient import MIN_SOUNDS, AmbientSound, duration_s, sound_files


class FakeSound:
    def __init__(self):
        self.played, self.stops = [], 0

    def play_audio(self, path):
        self.played.append(path)

    def stop_sound(self):
        self.stops += 1


class AmbientTest(unittest.TestCase):
    """Week 9 / Final Requirements 5.6: Station 2 ambient sound."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.files = sound_files(self.folder.name)
        self.sound = FakeSound()
        self.ambient = AmbientSound(self.sound, self.files, rng=random.Random(1))

    def tearDown(self):
        self.folder.cleanup()

    def run_for(self, seconds, start=0.0, step=0.02):
        t = start
        while t < start + seconds:
            self.ambient.update(t)
            t += step
        return t

    def test_at_least_five_short_sounds_are_generated(self):
        self.assertGreaterEqual(len(self.files), MIN_SOUNDS)
        for f in self.files:
            self.assertLess(duration_s(f), 1.5)

    def test_plays_continuously_every_1_to_5_s_never_the_same_twice(self):
        self.run_for(120)
        times = [t for t, _ in self.ambient.played]
        names = [f for _, f in self.ambient.played]
        self.assertGreater(len(times), 20)
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertGreaterEqual(min(gaps), 1.0 - 0.03)
        self.assertLessEqual(max(gaps), 5.0 + 0.03)
        self.assertTrue(all(a != b for a, b in zip(names, names[1:])))
        self.assertGreaterEqual(len(set(names)), MIN_SOUNDS)

    def test_toggle_pauses_and_restarts(self):
        t = self.run_for(10)
        self.assertFalse(self.ambient.toggle(t))
        self.assertEqual(self.sound.stops, 1)
        count = len(self.sound.played)
        t = self.run_for(20, start=t)
        self.assertEqual(len(self.sound.played), count)          # silent while paused
        self.assertTrue(self.ambient.toggle(t))
        self.run_for(2, start=t)
        self.assertGreater(len(self.sound.played), count)        # back on within a second or so

    def test_hold_keeps_status_cues_clear(self):
        t = self.run_for(5)
        self.ambient.hold(t, 3.0)
        count = len(self.sound.played)
        self.run_for(2.9, start=t)
        self.assertEqual(len(self.sound.played), count)


if __name__ == "__main__":
    unittest.main()
