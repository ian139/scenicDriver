# AWS Bucket Setup (S3)

Follow these steps to configure S3 for storing tiles and processed artifacts.

## 1) Install AWS CLI

Check if it is installed:

```bash
aws --version
```

If missing (Ubuntu):

```bash
sudo apt-get update
sudo apt-get install -y awscli
```

## 2) Configure Credentials (One-Time)

Run:

```bash
aws configure
```

Enter:
- **AWS Access Key ID**: your access key (starts with `AKIA...`)
- **AWS Secret Access Key**: your secret key (long string)
- **Default region name**: `us-east-1` (or your preferred region)
- **Default output format**: press Enter (defaults to `json`) or type `json`

## 3) Create the Bucket (One-Time)

Pick a globally unique bucket name, then run:

```bash
aws s3api create-bucket --bucket scenicdriver-data --region us-east-1
```

## 4) Set the Bucket Env Var

```bash
export SCENIC_S3_BUCKET=scenicdriver-data
```

## 5) Sync Local Data to S3

```bash
bash scripts/ingest/s3_sync.sh
```

The script syncs `data/raw/` (excluding `*.tif` and `*.npy`), `data/processed/`, and `models/` to `raw/`, `processed/`, and `models/` in the bucket. Set `DRY_RUN=1` to preview. Use `bash ...` so the script's executable bit does not matter. The local tile layout is defined in the [data contract](../../data/README.md).

## 6) Apply Lifecycle Rules (Optional)

Moves older tile images and `processed/` artifacts to cheaper storage.

```bash
aws s3api put-bucket-lifecycle-configuration \
  --bucket "$SCENIC_S3_BUCKET" \
  --lifecycle-configuration file://config/s3_lifecycle.json
```

The lifecycle config transitions tile images under the active acquisition root
`raw/sources/naip_3dep_v1/images/` (synced from
`data/raw/sources/naip_3dep_v1/images/`) and under the legacy Mapbox root
`raw/images/`, which the heuristic labeler and region report tooling still read.
Both move to `STANDARD_IA` after 30 days and `GLACIER` after 180 days; restore
GLACIER objects before S3-only thumbnail or annotator reads. `processed/` moves
after 60 and 365 days. Other `raw/` keys, including the NAIP/3DEP `cache/` and
`catalog/` snapshots, stay in `STANDARD`. No rule covers `raw/sources/mapbox_v1/`: that root holds only the
`tile_manifest.csv` used for source-shift comparison, and the Mapbox-era image
tiles are the legacy `raw/images/` root already listed above. It does not define a model retention
policy.

## 7) S3 Report Thumbnail Reads

Report generation accepts local raw data or an explicit S3 raw root:

```bash
uv run python scripts/reports/rebuild_report_from_labels.py \
  --labels-csv <labels.csv> \
  --raw-dir s3://$SCENIC_S3_BUCKET/raw \
  --s3-bucket "$SCENIC_S3_BUCKET" \
  --s3-only \
  --report-dir <tmp-report-dir>
```

When `--raw-dir s3://<bucket>/raw` is provided, that bucket is authoritative for report thumbnail reads and wins over `SCENIC_S3_BUCKET`.
