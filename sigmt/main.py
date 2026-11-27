"""
This is the first landing window for the SigMT
"""

import sys

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication, QPushButton, QDialog, QVBoxLayout, QLabel

from sigmt.gui.metronix import metronix
from sigmt.gui.phoenix import phoenix

if hasattr(Qt, 'AA_EnableHighDpiScaling'):
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)

if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)


class Welcome(QDialog):
    """
    Design of the welcome page. User can select the instrument based processing.
    """

    def __init__(self) -> None:
        """
        Constructor
        """
        super().__init__()
        self.metronix_button = None
        self.phoenix_button = None
        self.main_window = None
        self.init_ui()

    def init_ui(self) -> None:
        """
        Initial interface design

        :return: None
        """
        self.setWindowTitle('Welcome to SigMT | A Tool for Magnetotelluric Data Processing')
        self.setWindowIcon(QIcon(r'sigmt\images\sigmt.ico'))
        self.setGeometry(100, 100, 500, 500)
        layout = QVBoxLayout()

        layout.addStretch()
        # Add a welcome message label
        welcome_label = QLabel("Welcome to <b>SigMT</b>!", self)
        layout.addWidget(welcome_label, alignment=Qt.AlignHCenter)

        layout.addSpacing(50)

        select_label = QLabel("Select Instrument:", self)
        layout.addWidget(select_label, alignment=Qt.AlignHCenter)

        self.metronix_button = QPushButton('Metronix', self)
        self.phoenix_button = QPushButton(' Phoenix MTU-5C ', self)

        # Prevent default focus / highlight
        for btn in (self.metronix_button, self.phoenix_button):
            btn.setFocusPolicy(Qt.NoFocus)
            btn.setAutoDefault(False)

        layout.addWidget(self.metronix_button, alignment=Qt.AlignHCenter)
        layout.addWidget(self.phoenix_button, alignment=Qt.AlignHCenter)

        layout.addStretch()

        self.setLayout(layout)

        self.metronix_button.clicked.connect(self.open_metronix_main_window)
        self.phoenix_button.clicked.connect(self.open_phoenix_main_window)

    def open_metronix_main_window(self) -> None:
        """
        To open the metronix specific main window and close welcome page

        :return: None
        """
        self.main_window = metronix.MainWindow()
        self.main_window.show()
        self.close()

    def open_phoenix_main_window(self) -> None:
        """
        To open the phoenix specific main window and close welcome page

        :return: None
        """
        self.main_window = phoenix.MainWindow()
        self.main_window.show()
        self.close()


HELP_TEXT = """\
SigMT {version} - magnetotelluric data processing

Usage:
  sigmt                          Launch the GUI (instrument selection window)
  sigmt gui                      Same as above
  sigmt batch CONFIG [options]   Batch-process Phoenix data from a YAML config
  sigmt config PROJECT [options] Generate a starting batch config from a project folder
  sigmt --help                   Show this help
  sigmt --version                Show the SigMT version

Batch processing (Phoenix MTU-5C):
  sigmt batch runs.yaml                     Process every run marked run: true
  sigmt batch runs.yaml --dry-run           Check stations, channels, sampling rates and
                                            calibration files without processing
  sigmt batch runs.yaml --only atha21_20    Process only this station (by run name or site),
                                            even if it is marked run: false
  sigmt batch runs.yaml --only SITE1 SITE2  Process several named stations
  sigmt batch runs.yaml --if-exists skip    When an output already exists: rename (default,
                                            adds _run_2, _run_3, ...), overwrite, or skip

Config generation:
  sigmt config C:/path/to/project           Write <project>/sigmt_batch_config.yaml with one
                                            run per station (borrowed H set where needed)
  sigmt config C:/path/to/project -o runs.yaml --overwrite
  sigmt config C:/path/to/project --metadata-source recmeta

More detail:
  sigmt batch --help
  sigmt config --help
  Example config with every option: examples/phoenix_batch_example.yaml in the SigMT repo.

The commands sigmt-batch and sigmt-batch-config are equivalent to 'sigmt batch' and
'sigmt config'.
"""


def launch_gui() -> None:
    """
    Launch the GUI.

    :return: None
    """
    app = QApplication(sys.argv[:1])
    _ = app.font()
    entry = Welcome()
    entry.show()
    sys.exit(app.exec_())


def main(argv=None) -> None:
    """
    Main Function. Without arguments the GUI is launched; see HELP_TEXT for the
    other commands.

    :return: None
    """
    from sigmt.__version__ import __version__

    args = sys.argv[1:] if argv is None else list(argv)

    if not args or args[0] == "gui":
        if len(args) > 1:
            print(f"'sigmt gui' takes no arguments (got {' '.join(args[1:])}).\n"
                  "Run 'sigmt --help' for usage.", file=sys.stderr)
            sys.exit(2)
        launch_gui()
    elif args[0] in ("-h", "--help", "help"):
        print(HELP_TEXT.format(version=__version__))
    elif args[0] in ("-V", "--version"):
        print(f"SigMT {__version__}")
    elif args[0] == "batch":
        from sigmt.batch import phoenix_batch
        phoenix_batch.main(args[1:], prog="sigmt batch")
    elif args[0] == "config":
        from sigmt.batch import make_config
        make_config.main(args[1:], prog="sigmt config")
    else:
        print(f"Unknown command or option: {args[0]}\n", file=sys.stderr)
        print(HELP_TEXT.format(version=__version__), file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
