import logging
from typing import Optional


class ColoredFormatter(logging.Formatter):
    """Custom formatter that applies ANSI escape codes based on log level.

    Color mapping:
        - DEBUG     -> dark gray
        - INFO      -> no color
        - WARNING   -> yellow
        - ERROR     -> red
        - CRITICAL  -> bold red
    """

    COLORS = {
        logging.DEBUG: "\033[90m",
        logging.INFO: "",
        logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m",
        logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def __init__(
        self,
        fmt: Optional[str] = None,
        datefmt: Optional[str] = None,
        use_colors: bool = True,
    ) -> None:
        """Initialize the ColoredFormatter.

        Args:
            fmt (Optional[str]): Log message format string.
            datefmt (Optional[str]): Date/time format string.
            use_colors (bool): If True, apply ANSI color codes.
        """
        super().__init__(fmt, datefmt)
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record and wrap it in ANSI color codes.

        Args:
            record (logging.LogRecord): The log record to format.

        Returns:
            str: The formatted (and optionally colored) log message.
        """
        msg = super().format(record)

        if not self.use_colors:
            return msg

        color = self.COLORS.get(record.levelno, self.RESET)
        if record.levelno != logging.INFO:
            return f"{color}{msg}{self.RESET}"

        return msg
