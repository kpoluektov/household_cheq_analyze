import logging
from pathlib import Path

import boto3
from botocore.config import Config as BotoConfig

logger = logging.getLogger(__name__)


class S3Store:
    def __init__(
        self,
        endpoint_url: str,
        region: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
        images_prefix: str = "images/",
    ) -> None:
        self._bucket = bucket
        self._images_prefix = images_prefix.rstrip("/") + "/"
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            config=BotoConfig(signature_version="s3v4"),
        )

    def image_key(self, owner_id: int, series_id: str, photo_uuid: str) -> str:
        return f"{self._images_prefix}{owner_id}/{series_id}/{photo_uuid}.jpg"

    def upload_image(self, local_path: Path, key: str) -> None:
        self._client.upload_file(
            Filename=str(local_path),
            Bucket=self._bucket,
            Key=key,
            ExtraArgs={"ContentType": "image/jpeg"},
        )
        logger.info("uploaded to s3: s3://%s/%s", self._bucket, key)

    def download_bytes(self, key: str) -> bytes:
        obj = self._client.get_object(Bucket=self._bucket, Key=key)
        return obj["Body"].read()
