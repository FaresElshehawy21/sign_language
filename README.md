# Sign Language Recognition

Use the browser GUI to recognize one of 24 static American Sign Language fingerspelling letters. The app serves the trained landmark model and runs on your computer.

## Windows

1. Install Python 3.11 with the Python launcher.
2. Extract this folder and double-click `run-app.cmd`. The first launch downloads dependencies and the MediaPipe hand detector. Later launches reuse them.
3. The browser opens at `http://127.0.0.1:8000/`. Leave the terminal open while using the app. Press Ctrl+C in the terminal to stop it.

## Use the GUI

- Use **Start camera** and allow camera access. Show one hand and hold the sign still.
- Use **Upload image** to test a photo, or **Upload video** to test recorded frames.
- Camera and video use a five-of-seven frame vote. A low-confidence prediction or missing hand can leave the result unconfirmed.
- The vocabulary covers A?Y except J. Words, sentences, and dynamic signs are outside its scope.

Optional feedback and prediction metadata are stored locally under `data/`, which Git ignores.

## Docker

Docker Desktop must be in Linux-container mode.

```sh
docker build -t sign-language-api .
docker run --rm -p 127.0.0.1:8000:8000 sign-language-api
```

Open `http://127.0.0.1:8000/` after the server starts. Interactive API documentation is at `/docs`.

## Project documents

The [docs folder](docs/) contains the project report, presentation, teammate explanation, proposal, user guide, user-testing report, and live demo script.
