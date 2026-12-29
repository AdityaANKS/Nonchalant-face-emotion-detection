"""Visual system and session report widgets for the Windows desktop."""
import math
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QFont, QPainterPath
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar,
    QPushButton, QLineEdit, QScrollArea, QVBoxLayout, QWidget,
)
from nonchalant_affect.apps.session_review import clock, duration


STYLE = """
QWidget {background:#0e1115;color:#edf1f4;font:10pt "Segoe UI";}
QFrame#card, QPlainTextEdit, QTabWidget::pane {background:#171b21;border:1px solid #2b323a;border-radius:12px}
QTabWidget::pane {top:0px;padding:0px}
QTabBar::tab {background:#0e1115;color:#a9b1bc;border:0;border-bottom:2px solid #303641;padding:7px 18px;margin-bottom:6px;font-weight:600}
QTabBar::tab:selected {color:#96e4d0;border-bottom:2px solid #96e4d0}
QTabBar::tab:hover {color:white}
QPlainTextEdit {padding:10px;font:10pt "Consolas";selection-background-color:#36645d}
QLabel, QCheckBox, QWidget#transparent {background:transparent}
QCheckBox::indicator {background:#15191e;border:1px solid #7d8893;border-radius:4px;width:14px;height:14px}
QCheckBox::indicator:checked {background:#96e4d0;border:3px double #15191e}
QLabel#title {font:600 19pt "Segoe UI";letter-spacing:-1px}
QLabel#small {color:#adb7c4;font:9pt "Segoe UI"}
QLabel#mono {color:#acb8c4;font:10pt "Consolas"}
QLabel#number {font:600 21pt "Segoe UI";color:#f2f6fa}
QLabel#camera {background:#101419;color:#ced6df;border-radius:8px;font:11pt "Segoe UI"}
QLabel#teal {color:#96e4d0;font:600 11pt "Segoe UI"}
QLabel#action {color:#f3f6fa;font:600 15pt "Segoe UI"}
QPushButton,QComboBox,QLineEdit {background:#1d232b;border:1px solid #3b4450;border-radius:7px;padding:7px 11px}
QComboBox QAbstractItemView {background:#1d232b;selection-background-color:#36534f;color:white}
QPushButton:hover,QComboBox:hover {background:#283039;border-color:#697480}
QPushButton:focus,QComboBox:focus,QLineEdit:focus {border-color:#96e4d0}
QPushButton#primary {background:#96e4d0;color:#0c211c;font-weight:600;padding:9px 19px;border:none}
QPushButton#primary:hover {background:#b3f3e2}
QPushButton#suggest {background:#1a302e;color:#a4ead9;border-color:#466b64}
QPushButton#suggest:hover {background:#26403d}
QPushButton:disabled,QComboBox:disabled,QCheckBox:disabled {color:#82909e;background:#171b21;border-color:#2e353f}
QProgressBar {background:#303943;border:0;border-radius:2px;max-height:5px}
QProgressBar::chunk {background:#96e4d0;border-radius:2px}
QScrollArea {border:none}
QScrollBar:vertical {background:#171b21;width:9px}
QScrollBar::handle:vertical {background:#55606b;min-height:28px;border-radius:4px}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0}
"""


class Mark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(32, 32)
        self.setObjectName("transparent")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#96e4d0"), 3, Qt.SolidLine, Qt.RoundCap))
        for x, h in enumerate((5, 13, 23, 13, 7, 17, 9)):
            p.drawLine(3+x*4, 16-h//2, 3+x*4, 16+h//2)


class Preview(QLabel):
    """Idle viewfinder. The wireframe is decorative and contains no user data."""
    def paintEvent(self, event):
        if self.text() != "Camera off":
            return super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#101419"))
        p.setPen(QColor("#2d353e"))
        for x in range(w//2 % 20, w, 20):
            for y in range(h//2 % 20, h, 20):
                p.drawPoint(x, y)
        p.save()
        p.translate(w/2, h/2-19)
        scale = min((h-64)/186, w/280)
        p.scale(scale, scale)
        for sx in (-1, 1):
            for sy in (-1, 1):
                p.setPen(QPen(QColor("#79ac9f"), 1.4))
                p.drawLine(94*sx, 81*sy, 78*sx, 81*sy)
                p.drawLine(94*sx, 81*sy, 94*sx, 65*sy)
        # Parametric contour lines with a recessed eye band and projecting nose.
        rows = []
        for j in range(19):
            v = (j-9)/9.4
            width = 56 * (1-v*v)**.45 * (1-.20*max(v, 0))
            row = []
            for i in range(17):
                a = (i-8)*math.pi/16
                x, z = width*math.sin(a), math.cos(a)
                nose = math.exp(-((v-.12)/.18)**2 - (x/10)**2)
                eye = math.exp(-((v+.14)/.1)**2 - ((abs(x)-22)/14)**2)
                row.append(QPointF(x + 8*z - 10*nose, 77*v + 8*z + 4*nose - 4*eye))
            rows.append(row)
        for j, row in enumerate(rows):
            for i, point in enumerate(row):
                p.setPen(QPen(QColor("#46635f"), .7))
                if i:
                    p.drawLine(row[i-1], point)
                if j:
                    p.drawLine(rows[j-1][i], point)
                if i % 2 == 0 and j % 2 == 0:
                    p.setPen(QPen(QColor("#97c5ba"), 1.8, Qt.SolidLine, Qt.RoundCap))
                    p.drawPoint(point)
        # Feature contours give the idle mesh a readable face at small sizes.
        p.setPen(QPen(QColor("#9ac5ba"), 1.15))
        for side in (-1, 1):
            p.save()
            p.translate(7, 0)
            p.scale(side, 1)
            brow = QPainterPath(QPointF(10, -16))
            brow.quadTo(25, -24, 40, -16)
            p.drawPath(brow)
            eye = QPainterPath(QPointF(10, -6))
            eye.quadTo(23, -15, 36, -7)
            eye.quadTo(24, 0, 10, -6)
            p.drawPath(eye)
            p.restore()
        lip = QPainterPath(QPointF(-14, 37))
        lip.quadTo(5, 30, 25, 37)
        lip.quadTo(5, 45, -14, 37)
        p.drawPath(lip)
        nose = QPainterPath(QPointF(6, -5))
        nose.lineTo(0, 16)
        nose.quadTo(4, 22, 12, 18)
        p.drawPath(nose)
        p.restore()
        p.setFont(QFont("Segoe UI", 10))
        p.setPen(QColor("#c6d1d8"))
        p.drawText(0, h-36, w, 24, Qt.AlignCenter, "Camera off   ·   Start a session to begin")


def text(value, style=""):
    widget = QLabel(value)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(style)
    return widget


class ReviewDialog(QDialog):
    def __init__(self, parent, report, saved=False):
        super().__init__(parent)
        self.setWindowTitle("Nonchalant  /  Session summary")
        self.setStyleSheet(STYLE)
        self.resize(670, 610)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)
        top = QHBoxLayout()
        top.addWidget(Mark())
        top.addWidget(text("Session summary", "title"))
        top.addStretch()
        top.addWidget(text("Camera off", "small"))
        root.addLayout(top)
        stats = QFrame()
        stats.setObjectName("card")
        grid = QGridLayout(stats)
        grid.setContentsMargins(18, 12, 18, 14)
        pulse = f"{report.average:.0f} bpm" if report.average is not None else "—"
        for i, (name, value) in enumerate([
            ("Duration", clock(report.elapsed)), ("Face tracked", clock(report.tracked)),
            ("Mean pulse", pulse), ("Usable pulse", clock(report.pulse_seconds)),
        ]):
            grid.addWidget(text(name, "small"), 0, i)
            grid.addWidget(text(value, "action"), 1, i)
        root.addWidget(stats)
        if report.counts:
            lead = text(report.highlight(), "teal")
            lead.setWordWrap(True)
            root.addWidget(lead)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(2, 4, 12, 6)
        body.setSpacing(12)
        rows = QGridLayout()
        rows.setVerticalSpacing(10)
        rows.setHorizontalSpacing(18)
        rows.setColumnStretch(1, 1)
        for col, title in [(0, "OBSERVED ACTION"), (2, "COUNT"), (3, "TIME")]:
            rows.addWidget(text(title, "mono"), 0, col)
        for i, (name, count, seconds) in enumerate(report.rows(), 1):
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setRange(0, 1000)
            bar.setValue(min(1000, round(seconds / max(.001, report.elapsed) * 1000)))
            rows.addWidget(text(name), i, 0)
            rows.addWidget(bar, i, 1)
            rows.addWidget(text(str(count), "teal"), i, 2)
            rows.addWidget(text(duration(seconds), "mono"), i, 3)
        body.addLayout(rows)
        if not report.counts:
            body.addWidget(text("No sustained actions detected." if report.tracked else "No usable face tracking in this session."))
        if report.timeline:
            body.addSpacing(8)
            body.addWidget(text("RECENT EVENTS", "mono"))
            for t, name in sorted(report.timeline, reverse=True):
                body.addWidget(text(f"{clock(t)}      {name}", "small"))
        body.addStretch()
        scroll.setWidget(content)
        root.addWidget(scroll, 1)
        root.addWidget(text("Actions can overlap. Pulse averages use valid readings only.", "small"))
        bottom = QHBoxLayout()
        bottom.addWidget(text("Saved with session files" if saved else "In memory until the next session or exit", "teal"))
        bottom.addStretch()
        done = QPushButton("Done")
        done.setObjectName("primary")
        done.clicked.connect(self.accept)
        bottom.addWidget(done)
        root.addLayout(bottom)

FEELINGS = ("Happy", "Excited", "Content", "Grateful",
            "Calm", "Focused", "Curious", "Surprised",
            "Sad", "Lonely", "Bored", "Tired",
            "Anxious", "Tense", "Frustrated", "Angry",
            "Afraid", "Disgusted", "Neutral", "Mixed")


class FeelingDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("How do you feel?")
        self.choice = None
        layout = QVBoxLayout(self)
        layout.addWidget(text("How do you feel?", "action"))
        layout.addWidget(text("Choose one feeling or describe it in your own words.", "small"))
        grid = QGridLayout()
        layout.addLayout(grid)
        for i, name in enumerate(FEELINGS):
            button = QPushButton(name)
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked=False, value=name: self.choose(value))
            grid.addWidget(button, i//4, i%4)
        row = QHBoxLayout()
        self.custom = QLineEdit()
        self.custom.setMaxLength(32)
        self.custom.setPlaceholderText("Your own label")
        use = QPushButton("Use label")
        use.setObjectName("primary")
        use.setDefault(True)
        use.clicked.connect(lambda: self.choose(self.custom.text().strip()))
        row.addWidget(self.custom)
        row.addWidget(use)
        layout.addLayout(row)

    def choose(self, name):
        if name:
            self.choice = name
            self.accept()
