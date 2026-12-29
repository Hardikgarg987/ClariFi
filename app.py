import base64
import os
import tempfile
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
from flask import Flask, abort, render_template, request, send_from_directory



def enhance_audio(source, destination):
    # The sample and home page work before the model has been loaded.
    from web_model import enhance_audio as run_model
    run_model(source, destination)


# Only CSS belongs on the public static route.
app = Flask(__name__, static_folder="static/css", static_url_path="/static/css")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
inference_lock = Lock()


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/example/<name>")
def example(name):
    if name not in {"input.wav", "result.wav"}:
        abort(404)
    return send_from_directory("demo", name, mimetype="audio/wav")


@app.route("/health")
def health():
    return "OK", 200


def invalid(message, status=400):
    return render_template("index.html", error=message), status


@app.errorhandler(413)
def too_large(_error):
    return invalid("The upload exceeds 8 MiB. Please choose a smaller WAV.", 413)


def audio_uri(path):
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


@app.post("/enhance")
def enhance():
    upload = request.files.get("audiofile")
    if not upload or not upload.filename.lower().endswith(".wav"):
        return invalid("Choose a WAV recording.")

    with tempfile.TemporaryDirectory(prefix="clarifi-") as folder:
        original = Path(folder) / "input.wav"
        result = Path(folder) / "output.wav"
        upload.save(original)
        try:
            with sf.SoundFile(original) as wav:
                if wav.format not in {"WAV", "WAVEX"} or wav.channels not in (1, 2):
                    return invalid("Choose a mono or stereo WAV.")
                if not 8000 <= wav.samplerate <= 96000:
                    return invalid("Use a sample rate between 8 and 96 kHz.")
                if not wav.samplerate * 0.1 <= wav.frames <= 15 * wav.samplerate:
                    return invalid("Choose a recording between 0.1 and 15 seconds.")
                samples = wav.read(dtype="float32")
                if not np.isfinite(samples).all():
                    return invalid("Choose a WAV with finite sample values.")
                if len(samples) != wav.frames:
                    return invalid("The recording is incomplete.")
        except (RuntimeError, ValueError, OSError):
            return invalid("This file could not be decoded as a WAV.")

        try:
            with inference_lock:
                enhance_audio(str(original), str(result))
            page = render_template("result.html", original_file=audio_uri(original),
                                   enhanced_file=audio_uri(result))
            return page, 200, {"Cache-Control": "private, no-store"}
        except Exception:
            app.logger.exception("Audio enhancement failed")
            return invalid("Processing failed. Try another recording.", 500)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
