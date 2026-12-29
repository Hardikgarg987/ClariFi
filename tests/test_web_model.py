import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from web_model import enhance_audio


class ModelCompatibility(unittest.TestCase):
    def test_against_tensorflow_example(self):
        expected, rate = sf.read("demo/result.wav")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output.wav"
            enhance_audio("demo/input.wav", output)
            actual, actual_rate = sf.read(output)
        self.assertEqual(rate, actual_rate)
        self.assertEqual(len(expected), len(actual))
        # The public example was level-matched after inference.
        self.assertGreater(np.corrcoef(actual, expected)[0, 1], 0.999)

    def test_stereo_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "stereo.wav", Path(tmp) / "result.wav"
            sf.write(src, np.zeros((48000, 2)), 48000)
            enhance_audio(src, dest)
            data, rate = sf.read(dest)
            self.assertEqual(rate, 16000)
            self.assertEqual(data.shape, (16000,))
            self.assertTrue(np.isfinite(data).all())
