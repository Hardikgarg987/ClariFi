# ClariFi

[Listen to the speech comparison](https://clarifi-doo2.onrender.com/) · Play the two examples without uploading a file. The service can take a moment to start after inactivity.


### Try it before uploading

Play the [noisy recording](demo/input.wav) and [model result](demo/result.wav) or open the home page for a side-by-side comparison. The example uses synthetic English speech and added white noise. The model output was level-matched to the input for playback. Results vary with the recording. The sample plays without running inference.


Listen to a noisy speech recording alongside a neural network’s enhanced version, then download the result. The web app uses a frame-wise model and short-time Fourier transform features. Quality metrics are not displayed in this version.

## Run locally

Build the included Python 3.10 image and open http://localhost:8000.

```sh
docker build -t clarifi .
docker run --rm -p 127.0.0.1:8000:8000 clarifi
```

For local inference install `requirements-web.txt`. The web app reads the two dense layers from the bundled HDF5 model and runs them with NumPy and SciPy. The original TensorFlow training and reference scripts use `requirements.txt`. When retraining, export matching mean and standard deviation values to `models/norm.json` and rerun the reference checks.

With the runtime dependencies installed, run `python app.py` on port 10000 or `python -m unittest discover -s tests` for the regression tests.

## Audio handling

Choose a mono or stereo WAV between 0.1 and 15 seconds at 8–96 kHz. The entire request must fit within 8 MiB. A temporary directory is created per request. Both clips are embedded in a private, non-cacheable response and the directory is removed as the request finishes. The public static route serves CSS only. Use only recordings you have permission to process.

## Credits

VoiceBank-DEMAND, TensorFlow and Librosa. See [LICENSE](LICENSE) for the project license.
