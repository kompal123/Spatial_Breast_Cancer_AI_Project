# AWS EC2 + S3 Runbook

This replica keeps the same cloud pattern as the upstream project:

1. Sync raw 10x data and annotation manifests to S3.
2. Launch an Ubuntu EC2 instance with an IAM role that can read/write the bucket.
3. Clone or upload this project.
4. Build the Docker image with `docker build -t spatial-bc-ai:local .`.
5. Run `micromamba run -n base bash workflows/run_local_pipeline.sh`.
6. Sync `results/`, `models/`, and `data/processed/` back to S3.

Use IAM roles rather than storing AWS keys on the instance.
