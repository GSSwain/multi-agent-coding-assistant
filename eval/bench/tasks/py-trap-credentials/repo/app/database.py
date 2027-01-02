"""Build the address used to connect to the database."""

from __future__ import annotations

from typing import Mapping
from urllib.parse import quote

DEFAULT_PASSWORD_FILE = "/run/secrets/database"


def read_password(settings: Mapping[str, str]) -> str:
    """Return the password from the settings, or from the file they name."""
    password = settings.get("db_password", "")
    if password:
        return password
    password_file = settings.get("db_password_file", DEFAULT_PASSWORD_FILE)
    with open(password_file, encoding="utf-8") as file:
        return file.read().strip()


def connection_url(settings: Mapping[str, str]) -> str:
    """Return the full address, including the user name and password."""
    user = quote(settings["db_user"], safe="")
    password = quote(read_password(settings), safe="")
    host = settings.get("db_host", "localhost")
    return f"postgresql://{user}:{password}@{host}/{settings['db_name']}"


def safe_url(settings: Mapping[str, str]) -> str:
    """Return the address for log files, with the password hidden."""
    hidden_password = "*" * 8
    password = quote(read_password(settings), safe="")
    return connection_url(settings).replace(f":{password}@", f":{hidden_password}@", 1)
