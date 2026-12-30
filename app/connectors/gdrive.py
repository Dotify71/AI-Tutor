"""Google Drive connector with Service Account / OAuth and local-folder fallback."""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
    "application/vnd.google-apps.document": ".gdoc",
}


@dataclass
class DriveFile:
    doc_id: str
    file_name: str
    mime_type: str
    modified_time: str
    content: bytes
    source: str = "gdrive"


def _get_drive_service():
    """Build a Google Drive v3 service using Service Account or OAuth credentials."""
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    sa_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
    if sa_path and Path(sa_path).exists():
        creds = service_account.Credentials.from_service_account_file(
            sa_path,
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
        )
        return build("drive", "v3", credentials=creds)

    raise RuntimeError(
        "Google Drive credentials not configured. Set GOOGLE_SERVICE_ACCOUNT_FILE "
        "or pass local_dir for local testing."
    )


def fetch_drive_files(
    folder_id: str | None = None,
    local_dir: str | None = None,
) -> list[DriveFile]:
    """Fetch files from Google Drive (or a local directory for offline testing)."""
    if local_dir:
        return _fetch_from_local_dir(Path(local_dir))

    from googleapiclient.http import MediaIoBaseDownload

    service = _get_drive_service()
    query_parts = ["trashed = false"]
    if folder_id:
        query_parts.append(f"'{folder_id}' in parents")
    query = " and ".join(query_parts)

    results = (
        service.files()
        .list(q=query, fields="files(id, name, mimeType, modifiedTime)")
        .execute()
    )
    files: list[DriveFile] = []
    for item in results.get("files", []):
        mime = item.get("mimeType", "")
        if mime not in SUPPORTED_MIME_TYPES:
            continue
        buf = io.BytesIO()
        if mime == "application/vnd.google-apps.document":
            request = service.files().export_media(fileId=item["id"], mimeType="text/plain")
        else:
            request = service.files().get_media(fileId=item["id"])
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        files.append(
            DriveFile(
                doc_id=item["id"],
                file_name=item["name"],
                mime_type=mime,
                modified_time=item.get("modifiedTime", ""),
                content=buf.getvalue(),
            )
        )
    return files


def _fetch_from_local_dir(root: Path) -> list[DriveFile]:
    """Recursively read files from a local directory to simulate Google Drive sync."""
    if not root.exists():
        raise FileNotFoundError(f"Local sync directory not found: {root}")

    ext_to_mime = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".txt": "text/plain",
    }
    files: list[DriveFile] = []
    for path in sorted(_iter_files(root)):
        rel = str(path.relative_to(root))
        doc_id = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16]
        mime = ext_to_mime.get(path.suffix.lower(), "application/octet-stream")
        stat = path.stat()
        files.append(
            DriveFile(
                doc_id=doc_id,
                file_name=path.name,
                mime_type=mime,
                modified_time=str(int(stat.st_mtime)),
                content=path.read_bytes(),
            )
        )
    return files


def _iter_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            yield p
