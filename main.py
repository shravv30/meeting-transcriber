"""Meeting overlay: live transcript and important points.

Install:  pip install numpy soundcard faster-whisper PySide6 requests python-dotenv
Run:      python main.py
"""
import datetime
import re
import sys
import queue
import threading

import numpy as np
from PySide6.QtCore import Qt, QObject, Signal
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QTextEdit, QFrame
)

from check_mic import SAMPLE_RATE, get_mic, peak_level
from test_soundcard import get_meeting_audio
from test_stt import load_model, transcribe
from summarizer import (SummaryError, save_meeting, summarize,
                        to_markdown, transcript_text)

BLOCK_SECONDS = 0.25
SILENCE_LEVEL = 0.02       # raise to 0.02 in a noisy room
PAUSE_SECONDS = 0.8        # this much quiet = end of a sentence
MAX_PHRASE_SECONDS = 15

# A sentence containing one of these is shown under "Important points"
IMPORTANT = re.compile(
    r"\b(important|remember|deadline|due|submit|decided|agreed|action item|"
    r"i will|i'll|we will|we'll|need to|needs to|have to|has to|make sure|"
    r"don't forget|follow up|schedule|meeting on|meeting at|tomorrow|"
    r"next week|next month|monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday)\b", re.IGNORECASE)


def important_points(text):
    sentences = re.split(r"(?<=[.?!])\s+", text)
    return [s for s in sentences if IMPORTANT.search(s)]


class Worker(QObject):
    text_ready = Signal(str, str)   # speaker, text
    status = Signal(str)
    finished = Signal()

    def __init__(self):
        super().__init__()
        self.model = None
        self.stop_event = threading.Event()

    def start(self):
        self.stop_event = threading.Event()
        phrases = queue.Queue()
        for speaker, get_device in [("Me", get_mic), ("Others", get_meeting_audio)]:
            threading.Thread(target=self._record, daemon=True,
                             args=(speaker, get_device, phrases, self.stop_event)).start()
        threading.Thread(target=self._transcribe, daemon=True, args=(phrases,)).start()

    def stop(self):
        self.stop_event.set()

    def _record(self, speaker, get_device, phrases, stop_event):
        """Record one source and cut it into sentences at the pauses."""
        com = None
        if sys.platform == "win32":
            import ctypes
            com = ctypes.windll.ole32      # Windows needs this in each thread
            com.CoInitializeEx(None, 0)

        phrase, previous, quiet = [], None, 0.0
        try:
            with get_device().recorder(samplerate=SAMPLE_RATE) as rec:
                while not stop_event.is_set():
                    data = rec.record(numframes=int(BLOCK_SECONDS * SAMPLE_RATE))
                    if data.ndim > 1:
                        data = data.mean(axis=1)
                    data = data.astype("float32")

                    if peak_level(data) > SILENCE_LEVEL:
                        if not phrase and previous is not None:
                            phrase.append(previous)   # keeps the first word
                        phrase.append(data)
                        quiet = 0.0
                    elif phrase:
                        phrase.append(data)
                        quiet += BLOCK_SECONDS
                    previous = data

                    too_long = len(phrase) * BLOCK_SECONDS >= MAX_PHRASE_SECONDS
                    if phrase and (quiet >= PAUSE_SECONDS or too_long):
                        phrases.put((speaker, np.concatenate(phrase)))
                        phrase, quiet = [], 0.0
            if phrase:
                phrases.put((speaker, np.concatenate(phrase)))
        except Exception as e:
            self.text_ready.emit("Error", f"{speaker} audio: {e}")
        finally:
            phrases.put(None)             # tells the transcriber we are done
            if com:
                com.CoUninitialize()

    def _transcribe(self, phrases):
        try:
            if self.model is None:
                self.status.emit("Loading model...")
                self.model = load_model()
            if not self.stop_event.is_set():
                self.status.emit("Recording")

            finished_sources = 0
            while finished_sources < 2:
                item = phrases.get()
                if item is None:
                    finished_sources += 1
                    continue
                speaker, audio = item
                text = transcribe(self.model, audio)
                if text:
                    self.text_ready.emit(speaker, text)
        except Exception as e:
            self.stop_event.set()
            self.text_ready.emit("Error", str(e))
        self.finished.emit()


class Overlay(QWidget):
    summary_done = Signal(str, str)     # summary text, saved file path
    summary_failed = Signal(str, str)   # error message, saved file path

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(360, 440)

        self.recording = False
        self._drag_pos = None
        self.lines = []          # (time, speaker, text) for saving and summarizing

        self.worker = Worker()
        self.worker.text_ready.connect(self.add_text)
        self.worker.status.connect(self.set_status)
        self.worker.finished.connect(self.on_finished)
        self.summary_done.connect(self.on_summary_done)
        self.summary_failed.connect(self.on_summary_failed)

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
            QPushButton:disabled { background-color: #4b5563; }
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

        layout.addWidget(QLabel("Important points"))
        self.actions = QTextEdit()
        self.actions.setReadOnly(True)
        self.actions.setPlaceholderText("Key points will appear here...")
        layout.addWidget(self.actions, stretch=1)

        self.record_btn = QPushButton("Start recording")
        self.record_btn.clicked.connect(self.toggle_recording)
        layout.addWidget(self.record_btn)

    def toggle_recording(self):
        self.recording = not self.recording
        if self.recording:
            self.transcript.clear()
            self.actions.clear()
            self.lines.clear()
            self.record_btn.setText("Stop recording")
            self.worker.start()
        else:
            self.record_btn.setText("Finishing...")
            self.record_btn.setEnabled(False)
            self.worker.stop()

    def on_finished(self):
        self.recording = False
        if self.lines:
            self.record_btn.setText("Summarizing...")
            self.record_btn.setEnabled(False)
            self.set_status("Summarizing")
            threading.Thread(target=self._summarize_job,
                             args=(list(self.lines),), daemon=True).start()
        else:
            self._ready()

    def _ready(self):
        self.record_btn.setText("Start recording")
        self.record_btn.setEnabled(True)
        self.set_status("Idle")

    def _summarize_job(self, lines):
        """Runs in a background thread so the window never freezes."""
        started = lines[0][0]
        path = save_meeting(lines, started=started)   # save the transcript first
        try:
            text = to_markdown(summarize(transcript_text(lines)))
            save_meeting(lines, summary_md=text, started=started, path=path)
            self.summary_done.emit(text, str(path))
        except SummaryError as e:
            self.summary_failed.emit(str(e), str(path))
        except Exception as e:
            self.summary_failed.emit(f"Unexpected error: {e}", str(path))

    def on_summary_done(self, text, path):
        self.actions.setMarkdown(text)
        self.transcript.append(f"\nSaved to {path}")
        self._ready()

    def on_summary_failed(self, error, path):
        self.transcript.append(f"\nSummary failed: {error}\nTranscript saved to {path}")
        self._ready()

    def set_status(self, text):
        color = "#ef4444" if text == "Recording" else "#9ca3af"
        self.status.setText(f"● {text}")
        self.status.setStyleSheet(f"color: {color}; font-weight: bold;")

    def add_text(self, speaker, text):
        now = datetime.datetime.now()
        if speaker != "Error":
            self.lines.append((now, speaker, text))
        self.transcript.append(f"[{now:%H:%M:%S}] {speaker}: {text}")
        if speaker != "Error":
            for point in important_points(text):
                self.actions.append(f"• {speaker}: {point}")

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()
        QApplication.quit()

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