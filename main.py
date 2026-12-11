import sys
import queue
import threading
import numpy as np
import sounddevice as sd
import soundcard as sc
from faster_whisper import WhisperModel
from PySide6.QtCore import Qt, QObject, Signal
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QFrame
)

SAMPLE_RATE = 16000
MIC_DEVICE = 2             # headset mic (check with list_devices.py)
MIC_GAIN = 1.0
LOOPBACK_GAIN = 1.0        # meeting/video audio
BLOCK_SECONDS = 0.5
SILENCE_LEVEL = 0.01
PAUSE_BLOCKS = 2           # 2 quiet blocks (~1 s) = end of a phrase
MAX_PHRASE_SECONDS = 20
MIN_PHRASE_SECONDS = 0.7


def resample(x, target_len):
    if len(x) == target_len:
        return x
    return np.interp(np.linspace(0, len(x) - 1, target_len),
                     np.arange(len(x)), x).astype("float32")


class Worker(QObject):
    text_ready = Signal(str)
    status = Signal(str)

    def __init__(self):
        super().__init__()
        self.audio_q = queue.Queue()
        self.mic_q = queue.Queue()
        self.loop_q = queue.Queue()
        self.running = False
        self.model = None

    def start(self):
        self.running = True
        self.audio_q = queue.Queue()
        self.mic_q = queue.Queue()
        self.loop_q = queue.Queue()
        threading.Thread(target=self._record_mic, daemon=True).start()
        threading.Thread(target=self._record_loopback, daemon=True).start()
        threading.Thread(target=self._mixer, daemon=True).start()
        threading.Thread(target=self._transcribe, daemon=True).start()

    def stop(self):
        self.running = False

    def _record_mic(self):
        rate = int(sd.query_devices(MIC_DEVICE)["default_samplerate"])
        try:
            with sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                device=MIC_DEVICE) as s:
                while self.running:
                    data, _ = s.read(int(BLOCK_SECONDS * rate))
                    self.mic_q.put(data.flatten())
        except Exception as e:
            self.status.emit(f"Mic error: {e}")
        self.mic_q.put(None)

    def _record_loopback(self):
        try:
            speaker = sc.default_speaker()
            loop = sc.get_microphone(id=str(speaker.name), include_loopback=True)
            with loop.recorder(samplerate=SAMPLE_RATE, channels=1) as rec:
                while self.running:
                    data = rec.record(numframes=int(BLOCK_SECONDS * SAMPLE_RATE))
                    self.loop_q.put(data.flatten().astype("float32"))
        except Exception as e:
            self.status.emit(f"Loopback error: {e}")
        self.loop_q.put(None)

    def _mixer(self):
        out_len = int(BLOCK_SECONDS * SAMPLE_RATE)
        count = 0
        while True:
            mic = self.mic_q.get()
            loop = self.loop_q.get()
            if mic is None or loop is None:
                break
            mic = resample(mic, out_len)
            loop = resample(loop, out_len)
            count += 1
            if count % 4 == 0:
                print(f"levels: mic={np.abs(mic).max():.3f}  "
                      f"meeting={np.abs(loop).max():.3f}")
            mix = mic * MIC_GAIN + loop * LOOPBACK_GAIN
            self.audio_q.put(np.clip(mix, -1.0, 1.0))
        self.audio_q.put(None)

    def _transcribe(self):
        if self.model is None:
            self.status.emit("Loading model...")
            self.model = WhisperModel("base", device="cpu", compute_type="int8")
        self.status.emit("Recording")

        phrase, quiet = [], 0
        while True:
            chunk = self.audio_q.get()
            if chunk is None:
                self._flush(phrase)
                break

            loud = float(np.abs(chunk).max()) > SILENCE_LEVEL
            if loud:
                phrase.append(chunk)
                quiet = 0
            elif phrase:
                phrase.append(chunk)
                quiet += 1

            seconds = len(phrase) * BLOCK_SECONDS
            if phrase and (quiet >= PAUSE_BLOCKS or seconds >= MAX_PHRASE_SECONDS):
                self._flush(phrase)
                phrase, quiet = [], 0
        self.status.emit("Idle")

    def _flush(self, phrase):
        if not phrase or len(phrase) * BLOCK_SECONDS < MIN_PHRASE_SECONDS:
            return
        audio = np.concatenate(phrase)
        peak = float(np.abs(audio).max())
        if peak > 0.01:
            audio = audio / peak * 0.9
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=True)
        text = " ".join(s.text.strip() for s in segments).strip()
        if text:
            self.text_ready.emit(text)


class Overlay(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(360, 440)

        self.recording = False
        self._drag_pos = None

        self.worker = Worker()
        self.worker.text_ready.connect(self.add_text)
        self.worker.status.connect(self.set_status)

        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        card = QFrame()
        card.setObjectName("card")
        card.setStyleSheet("""
            #card {
                background-color: rgba(25, 27, 34, 245);
                border-radius: 16px;
            }
            QLabel { color: #e6e6e6; }
            QTextEdit {
                background-color: rgba(255, 255, 255, 12);
                color: #dcdcdc;
                border: none;
                border-radius: 8px;
                padding: 6px;
            }
            QPushButton {
                background-color: #3b82f6;
                color: white;
                border: none;
                border-radius: 8px;
                padding: 8px 14px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #2563eb; }
            #closeBtn {
                background-color: transparent;
                color: #999;
                padding: 2px 8px;
            }
            #closeBtn:hover { color: white; }
        """)
        outer.addWidget(card)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)

        header = QHBoxLayout()
        self.status = QLabel("● Idle")
        self.status.setStyleSheet("color: #9ca3af; font-weight: bold;")
        close_btn = QPushButton("✕")
        close_btn.setObjectName("closeBtn")
        close_btn.clicked.connect(self.close)
        header.addWidget(self.status)
        header.addStretch()
        header.addWidget(close_btn)
        layout.addLayout(header)

        layout.addWidget(QLabel("Live transcript"))
        self.transcript = QTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText("Transcript will appear here...")
        layout.addWidget(self.transcript, stretch=2)

        layout.addWidget(QLabel("Action items"))
        self.actions = QTextEdit()
        self.actions.setReadOnly(True)
        self.actions.setPlaceholderText("Detected tasks will appear here...")
        layout.addWidget(self.actions, stretch=1)

        self.record_btn = QPushButton("Start recording")
        self.record_btn.clicked.connect(self.toggle_recording)
        layout.addWidget(self.record_btn)

    def toggle_recording(self):
        self.recording = not self.recording
        if self.recording:
            self.record_btn.setText("Stop recording")
            self.worker.start()
        else:
            self.record_btn.setText("Start recording")
            self.worker.stop()

    def set_status(self, text):
        color = "#ef4444" if text == "Recording" else "#9ca3af"
        self.status.setText(f"● {text}")
        self.status.setStyleSheet(f"color: {color}; font-weight: bold;")

    def add_text(self, text):
        self.transcript.append(text)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_pos = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )

    def mouseMoveEvent(self, event):
        if self._drag_pos and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Overlay()
    window.show()
    sys.exit(app.exec())