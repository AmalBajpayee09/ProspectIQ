# ProspectIQ — optional BigQuery/dbt example

This directory contains inherited staging and conversion-by-job transformations. It is not needed for the local ML demo.

Install dbt-bigquery using this directory's Dockerfile or a separate environment. Configure Google Application Default Credentials with access to **your own** BigQuery project, set `GOOGLE_CLOUD_PROJECT`, and load the source tables described in `models/staging/_sources.yml` using the expected schema. Then run from this directory:

```bash
dbt debug --profiles-dir .
dbt build --profiles-dir .
```

The companion `airflow/` example schedules these commands. It needs the same project, source tables, permissions and a configured local Airflow environment. No external cloud resources are provisioned or claimed as deployed by this archive.
