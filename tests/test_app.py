import base64
import io
import re
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import app


def sample(rate, seconds, level=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes(bytes([level, 0]) * (rate * seconds))
    return buf.getvalue()


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def upload(self, data):
        return self.client.post("/enhance", data={"audiofile": (io.BytesIO(data), "same.wav")})

    def test_validation(self):
        self.assertEqual(self.client.post("/enhance").status_code, 400)
        self.assertEqual(self.upload(b"not a WAV").status_code, 400)
        self.assertEqual(self.upload(sample(8000, 20)).status_code, 400)
        self.assertEqual(self.upload(bytes(8 * 1024 * 1024)).status_code, 413)

    def test_isolation_and_duration(self):
        paths = []

        def copy(src, dest):
            paths.append(Path(src))
            Path(dest).write_bytes(Path(src).read_bytes())

        with patch.object(app, "enhance_audio", copy):
            for level in (1, 2):
                raw = sample(48000, 6, level)
                response = self.upload(raw)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"base64," + base64.b64encode(raw), response.data)
                self.assertFalse(paths[-1].parent.exists())
        self.assertNotEqual(*paths)
        self.assertEqual(self.client.get("/static/uploads/same.wav").status_code, 404)

    def test_sample(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        for name in ("input.wav", "result.wav"):
            with self.client.get("/example/" + name) as response:
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.data[:4], b"RIFF")
        self.assertEqual(self.client.get("/example/unknown.wav").status_code, 404)

    def test_model(self):
        response = self.upload(sample(16000, 2))
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["Cache-Control"])
        data = re.search(rb'download="enhanced.wav" href="data:audio/wav;base64,([^"]+)', response.data)
        with wave.open(io.BytesIO(base64.b64decode(data[1]))) as audio:
            self.assertEqual(audio.getframerate(), 16000)
            self.assertEqual(audio.getnframes(), 32000)
