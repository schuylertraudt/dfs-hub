#!/usr/bin/env bash
# dk-nfl-ranker VPS setup (Debian/Ubuntu). Idempotent: rerun to deploy a new version.
#
#   sudo deploy/setup.sh --domain draft.example.com [--user me] [--tls --email you@example.com]
#                        [--app-dir /opt/dk-nfl-ranker] [--no-build]
#
# Installs nginx, Python venv, cron, logrotate; copies the code to --app-dir; creates the
# system user "dkr" that runs builds; asks for FP_API_KEY and optional BP_API_KEY (stored in APP/.env, mode 600,
# never under a served path) and the basic-auth password; installs the nginx site, the
# rebuild-button service (systemd), the crontab and logrotate; runs a first build.
set -euo pipefail

DOMAIN="_"
AUTH_USER="draft"
APP="/opt/dk-nfl-ranker"
TLS=0
EMAIL=""
BUILD=1
RUN_USER="dkr"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2 ;;
    --user) AUTH_USER="$2"; shift 2 ;;
    --app-dir) APP="$2"; shift 2 ;;
    --tls) TLS=1; shift ;;
    --email) EMAIL="$2"; shift 2 ;;
    --no-build) BUILD=0; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

[[ $EUID -eq 0 ]] || { echo "run as root (sudo)" >&2; exit 1; }
if [[ $TLS -eq 1 && "$DOMAIN" == "_" ]]; then echo "--tls needs --domain" >&2; exit 64; fi

echo "== packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
PKGS=(nginx apache2-utils python3 python3-venv rsync cron logrotate tzdata)
[[ $TLS -eq 1 ]] && PKGS+=(certbot python3-certbot-nginx)
apt-get install -y -q "${PKGS[@]}"

python3 - <<'PY' || { echo "Python 3.11+ required" >&2; exit 1; }
import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)
PY

echo "== user and code"
id -u "$RUN_USER" >/dev/null 2>&1 || useradd --system --home-dir "$APP" --shell /usr/sbin/nologin "$RUN_USER"
mkdir -p "$APP"
rsync -a --delete \
  --exclude '.env' --exclude '.venv/' --exclude 'out/' --exclude 'data/' --exclude 'logs/' \
  --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '.git/' \
  "$SRC/" "$APP/"
mkdir -p "$APP/out" "$APP/data/raw" "$APP/logs"
chown -R root:root "$APP"
chown -R "$RUN_USER:$RUN_USER" "$APP/out" "$APP/data" "$APP/logs"
chmod 755 "$APP" "$APP/web" "$APP/out"
chmod 750 "$APP/data" "$APP/logs"

echo "== python venv"
[[ -x "$APP/.venv/bin/python" ]] || python3 -m venv "$APP/.venv"
"$APP/.venv/bin/pip" install -q --upgrade pip
"$APP/.venv/bin/pip" install -q -r "$APP/requirements.txt"

echo "== FantasyPros key"
if [[ ! -s "$APP/.env" ]] || ! grep -q '^FP_API_KEY=.\+' "$APP/.env"; then
  read -rsp "FP_API_KEY (typing is hidden): " KEY </dev/tty; echo
  [[ -n "$KEY" ]] || { echo "empty key" >&2; exit 1; }
  umask 077
  printf 'FP_API_KEY=%s\n' "$KEY" > "$APP/.env"
  unset KEY
fi
if ! grep -q '^BP_API_KEY=.\+' "$APP/.env"; then
  echo "== BettingPros key (optional: player props for projections; Enter to skip)"
  read -rsp "BP_API_KEY (typing is hidden): " KEY </dev/tty || KEY=""; echo
  if [[ -n "$KEY" ]]; then
    sed -i '/^BP_API_KEY=/d' "$APP/.env"
    printf 'BP_API_KEY=%s\n' "$KEY" >> "$APP/.env"
  fi
  unset KEY
fi
chown "$RUN_USER:$RUN_USER" "$APP/.env"
chmod 600 "$APP/.env"

echo "== basic auth"
HTP=/etc/nginx/dk-nfl-ranker.htpasswd
if [[ ! -f "$HTP" ]] || ! grep -q "^${AUTH_USER}:" "$HTP"; then
  if [[ -f "$HTP" ]]; then htpasswd -B "$HTP" "$AUTH_USER"; else htpasswd -B -c "$HTP" "$AUTH_USER"; fi
fi
chown root:www-data "$HTP"
chmod 640 "$HTP"

echo "== nginx"
SITE=/etc/nginx/sites-available/dk-nfl-ranker
# Always install the current template. If a certificate already exists for the domain,
# certbot re-adds the TLS block below (no new certificate is requested).
sed -e "s#__DOMAIN__#${DOMAIN}#g" -e "s#__APP__#${APP}#g" "$APP/deploy/nginx.conf" > "$SITE"
ln -sf "$SITE" /etc/nginx/sites-enabled/dk-nfl-ranker
if [[ "$DOMAIN" == "_" && -L /etc/nginx/sites-enabled/default ]]; then rm /etc/nginx/sites-enabled/default; fi
nginx -t
systemctl enable --now nginx
systemctl reload nginx

if [[ $TLS -eq 1 || ( "$DOMAIN" != "_" && -d "/etc/letsencrypt/live/$DOMAIN" ) ]]; then
  echo "== TLS (certbot)"
  command -v certbot >/dev/null || apt-get install -y -q certbot python3-certbot-nginx
  if [[ -n "$EMAIL" ]]; then EM=(--email "$EMAIL"); else EM=(--register-unsafely-without-email); fi
  certbot --nginx -d "$DOMAIN" --redirect --keep-until-expiring --non-interactive --agree-tos "${EM[@]}"
fi

echo "== rebuild-button service"
sed -e "s#__APP__#${APP}#g" "$APP/deploy/dk-nfl-ranker-trigger.service" > /etc/systemd/system/dk-nfl-ranker-trigger.service
systemctl daemon-reload
systemctl enable dk-nfl-ranker-trigger
systemctl restart dk-nfl-ranker-trigger

echo "== cron and logrotate"
# The schedule (US Eastern, DST-aware) lives in ranker/schedule.py; cron only ticks.
crontab -u "$RUN_USER" - <<CRON
# dk-nfl-ranker: ranker.schedule decides whether a build is due
*/15 * * * * cd $APP && $APP/.venv/bin/python -m ranker.schedule >> $APP/logs/build.log 2>&1
CRON
sed -e "s#__APP__#${APP}#g" "$APP/deploy/logrotate.conf" > /etc/logrotate.d/dk-nfl-ranker
systemctl enable --now cron

if [[ $BUILD -eq 1 ]]; then
  echo "== first build"
  sudo -u "$RUN_USER" bash -c "cd $APP && .venv/bin/python -m ranker.schedule --force" | tee -a "$APP/logs/build.log" || \
    echo "first build failed; see $APP/logs/build.log"
fi

echo "== done"
sudo -u "$RUN_USER" bash -c "cd $APP && .venv/bin/python -m ranker.schedule --next"
