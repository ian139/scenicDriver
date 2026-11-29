# Refuse stale query versions at build time, rather than silently fixing them.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c AS checked-assets
WORKDIR /app
COPY scripts/deploy/stamp_frontend_version.py scripts/deploy/stamp_frontend_version.py
COPY apps/new_england_north/index.html apps/new_england_north/viewer.js apps/new_england_north/styles.css apps/new_england_north/
RUN python scripts/deploy/stamp_frontend_version.py --check

# Runs as the image's unprivileged nginx user (UID 101) on port 8080.
FROM nginxinc/nginx-unprivileged:1.28.0-alpine@sha256:c97ff0bf7cbae369953c6da1232ec14ad9f971d66360c5698db0856a4cd657a0
COPY apps/new_england_north/nginx.beta.conf /etc/nginx/conf.d/default.conf
COPY --from=checked-assets /app/apps/new_england_north/ /usr/share/nginx/html/
EXPOSE 8080
