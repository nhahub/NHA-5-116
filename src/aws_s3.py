import argparse
import os
from typing import Optional
import boto3
from botocore.exceptions import BotoCoreError, ClientError


def upload_file_to_s3(local_path: str, bucket: str, s3_key: str, region: Optional[str] = None) -> bool:
    """Upload a local artifact or dataset file to an Amazon S3 bucket."""
    if not os.path.exists(local_path):
        print(f"[ERROR] Local file not found: {local_path}")
        return False

    s3_client = boto3.client("s3", region_name=region) if region else boto3.client("s3")
    try:
        s3_client.upload_file(local_path, bucket, s3_key)
        print(f"[SUCCESS] Uploaded {local_path} -> s3://{bucket}/{s3_key}")
        return True
    except (BotoCoreError, ClientError) as exc:
        print(f"[ERROR] S3 upload failed: {exc}")
        return False


def download_file_from_s3(bucket: str, s3_key: str, local_path: str, region: Optional[str] = None) -> bool:
    """Download a dataset or model artifact from Amazon S3."""
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    s3_client = boto3.client("s3", region_name=region) if region else boto3.client("s3")
    try:
        s3_client.download_file(bucket, s3_key, local_path)
        print(f"[SUCCESS] Downloaded s3://{bucket}/{s3_key} -> {local_path}")
        return True
    except (BotoCoreError, ClientError) as exc:
        print(f"[ERROR] S3 download failed: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="AWS S3 sync helper for AI4I 2020 Predictive Maintenance")
    parser.add_argument("--action", choices=["upload", "download"], required=True)
    parser.add_argument("--bucket", required=True, help="Target S3 bucket name")
    parser.add_argument("--s3-key", required=True, help="Object key inside S3 bucket")
    parser.add_argument("--local-path", required=True, help="Local file path")
    parser.add_argument("--region", default=None, help="Optional AWS region (e.g., us-east-1)")
    args = parser.parse_args()

    if args.action == "upload":
        upload_file_to_s3(args.local_path, args.bucket, args.s3_key, args.region)
    else:
        download_file_from_s3(args.bucket, args.s3_key, args.local_path, args.region)


if __name__ == "__main__":
    main()
