"""Optional Fernet-encrypted secret records with a caller-owned master key."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .errors import CapabilityUnavailableError, InvalidInputError
from .temporary import allocate_file


class EncryptedSecretStore:
    """One authenticated, atomic ciphertext per account; never store the master key.

    The caller must supply the key from a trusted vault or password-derived key
    manager. This implementation does not generate or persist a plaintext key.
    """

    def __init__(self, directory: str | Path, key: bytes) -> None:
        try:
            from cryptography.fernet import Fernet

            self._cipher: Any = Fernet(key)
        except (ImportError, ValueError, TypeError):
            raise CapabilityUnavailableError(
                "Encrypted storage requires cryptography and a valid external master key."
            ) from None
        self._root = Path(directory).expanduser().absolute()
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self._root.is_symlink() or not self._root.is_dir():
            raise InvalidInputError("Secret store requires a private real directory.")
        if os.name == "posix":
            info = self._root.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise InvalidInputError("Secret store directory must be private to its owner.")

    def _path(self, name: str) -> Path:
        if not isinstance(name, str) or not 1 <= len(name) <= 256 or not name.isprintable():
            raise InvalidInputError("Invalid secret account.")
        path = self._root / (hashlib.sha256(name.encode()).hexdigest() + ".secret")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise InvalidInputError("Unsafe secret record path.")
        return path

    def set(self, name: str, value: str) -> None:
        path = self._path(name)
        if not isinstance(value, str) or not value or len(value.encode()) > 16384:
            raise InvalidInputError("Secret exceeds its storage bound.")
        token = self._cipher.encrypt(json.dumps({"account": name, "value": value}).encode())
        fd, temp = allocate_file(self._root, prefix=".secret-")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(token)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            Path(temp).unlink(missing_ok=True)

    def get(self, name: str) -> str | None:
        path = self._path(name)
        try:
            with path.open("rb") as stream:
                raw = stream.read(131073)
        except FileNotFoundError:
            return None
        try:
            if len(raw) > 131072:
                raise ValueError
            record = json.loads(self._cipher.decrypt(raw))
            value = record["value"]
            if record["account"] != name or not isinstance(value, str):
                raise ValueError
            return value
        except Exception:
            raise CapabilityUnavailableError("Secret record authentication failed.") from None

    def delete(self, name: str) -> bool:
        path = self._path(name)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        return True
