# Refuse stale query versions at build time, rather than silently fixing them.
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS checked-assets
WORKDIR /app
COPY scripts/deploy/stamp_frontend_version.py scripts/deploy/stamp_frontend_version.py
COPY apps/new_england_north/index.html apps/new_england_north/viewer.js apps/new_england_north/styles.css apps/new_england_north/
RUN python scripts/deploy/stamp_frontend_version.py --check

# Runs as the image's unprivileged nginx user (UID 101) on port 8080.
FROM nginxinc/nginx-unprivileged:1.31.7-alpine@sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e
COPY apps/new_england_north/nginx.beta.conf /etc/nginx/conf.d/default.conf
COPY --from=checked-assets /app/apps/new_england_north/ /usr/share/nginx/html/
EXPOSE 8080
