"""Local development chapter storage: the three R2 (S3) calls the app uses,
over files under settings.LOCAL_DATA_DIR/r2. Never used in production."""

from __future__ import annotations

import io
from pathlib import Path

from botocore.exceptions import ClientError


class LocalR2:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, bucket: str, key: str) -> Path:
        p = (self.root / bucket / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"key escapes the local store: {key}")
        return p

    def put_object(self, Bucket: str, Key: str, Body, **_kwargs) -> dict:
        p = self._path(Bucket, Key)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = Body.read() if hasattr(Body, "read") else Body
        if isinstance(data, str):
            data = data.encode("utf-8")
        p.write_bytes(data)
        return {}

    def get_object(self, Bucket: str, Key: str, **_kwargs) -> dict:
        p = self._path(Bucket, Key)
        if not p.is_file():
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": Key}}, "GetObject")
        return {"Body": io.BytesIO(p.read_bytes())}

    def delete_objects(self, Bucket: str, Delete: dict, **_kwargs) -> dict:
        deleted = []
        for obj in Delete.get("Objects", []):
            p = self._path(Bucket, obj["Key"])
            if p.is_file():
                p.unlink()
            deleted.append({"Key": obj["Key"]})
        return {"Deleted": deleted}
