# Deploying dk-nfl-ranker on a Linux server

## 1. Requirements

| Item | Requirement |
|---|---|
| OS | Debian 12, or Ubuntu 24.04. Ubuntu 22.04 ships Python 3.10 and is refused (3.11+ required). |
| RAM | 2 GB minimum. A build peaks at about 1.3 GB (339-player main slate). With 1 GB, add swap (step 2). |
| CPU / disk | 1 vCPU is enough: a main-slate build takes 70-90 s. About 1 GB of disk. |
| Access | root or sudo over SSH. |
| Network | Inbound 80 and 443. Outbound HTTPS to api.fantasypros.com, the apt mirrors, PyPI, and Let's Encrypt. |
| Domain | Optional, but required for HTTPS. Without HTTPS the site password crosses the network in clear text. |
| Secrets | Your FantasyPros API key. |

## 2. Prepare the server

```bash
# DNS first (only if using a domain): create an A record, e.g. dfshub.capitaltechnologies.net -> <server IPv4>.
# Wait until it resolves:
dig +short dfshub.capitaltechnologies.net

sudo apt update && sudo apt -y upgrade
sudo apt install -y git

# Firewall (skip if your provider firewall handles it)
sudo apt install -y ufw
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw --now enable

# Swap, only on a 1 GB server
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 3. Get the code

The repository is private. Clone it with an SSH deploy key or a GitHub token. Example with an SSH key added to your GitHub account:

```bash
git clone -b ccr-e0c62a99-jmk1s4 git@github.com:schuylertraudt/dfs-hub.git ~/dfs-hub
cd ~/dfs-hub/dk-nfl-ranker
```

The clone is only a source copy. `setup.sh` installs the app to `/opt/dk-nfl-ranker`, and that copy is what runs.

## 4. Run the installer

With a domain and HTTPS (recommended):

```bash
sudo deploy/setup.sh --domain dfshub.capitaltechnologies.net --user draft --tls --email you@example.com
```

Without a domain (plain HTTP on the server IP):

```bash
sudo deploy/setup.sh --user draft
```

It prompts for:
1. `FP_API_KEY`: your FantasyPros key. It is typed hidden and stored in `/opt/dk-nfl-ranker/.env` (mode 600, owner `dkr`).
2. The site password for user `draft`, entered twice.

It then:
- installs nginx, the Python venv, cron and logrotate;
- creates the system user `dkr`;
- installs the nginx site, the TLS certificate (with `--tls`), the rebuild-button service (`dk-nfl-ranker-trigger`), the cron tick and log rotation;
- runs a first build (about 2 minutes).

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--domain` | `_` (any host) | Server name for nginx and the certificate. |
| `--user` | `draft` | Basic-auth username. |
| `--tls` | off | Get a Let's Encrypt certificate and redirect HTTP to HTTPS. Requires `--domain`. |
| `--email` | none | Contact for Let's Encrypt expiry notices. |
| `--app-dir` | `/opt/dk-nfl-ranker` | Install location. |
| `--no-build` | off | Skip the first build. |

If the server already hosts other nginx sites, use `--domain`. With the default `_`, the installer disables nginx's `default` site.

## 5. Verify

```bash
# Upcoming scheduled builds (US Eastern)
sudo -u dkr bash -c 'cd /opt/dk-nfl-ranker && .venv/bin/python -m ranker.schedule --next'

# The cron tick
sudo crontab -u dkr -l

# Build log
tail -n 50 /opt/dk-nfl-ranker/logs/build.log

# Published slates; stale must be false
python3 -c "import json;[print(s['dir'],s['stale'],s['built_utc']) for s in json.load(open('/opt/dk-nfl-ranker/out/index.json'))['slates']]"

# HTTP: 401 without a password, 200 with one
curl -s -o /dev/null -w '%{http_code}\n' https://dfshub.capitaltechnologies.net/
curl -s -o /dev/null -w '%{http_code}\n' -u draft https://dfshub.capitaltechnologies.net/data/index.json
```

Then open `https://dfshub.capitaltechnologies.net/` on your phone and log in. Add the page to the home screen.

## 6. Operating it

| Task | Command |
|---|---|
| Build now | The **Rebuild now** button on the page. From the shell: `sudo -u dkr bash -c 'cd /opt/dk-nfl-ranker && .venv/bin/python -m ranker.schedule --force'` (no cooldown) |
| Button service | `systemctl status dk-nfl-ranker-trigger`, `journalctl -u dk-nfl-ranker-trigger -n 50` |
| Watch a build | `tail -f /opt/dk-nfl-ranker/logs/build.log` |
| Deploy new code | `cd ~/dfs-hub && git pull && sudo dk-nfl-ranker/deploy/setup.sh --domain dfshub.capitaltechnologies.net --user draft --no-build`. Key, password, data and certificate are kept. The nginx site is rewritten from the template and certbot re-applies the existing certificate. |
| Change the site password | `sudo htpasswd -B /etc/nginx/dk-nfl-ranker.htpasswd draft` |
| Add another user | `sudo htpasswd -B /etc/nginx/dk-nfl-ranker.htpasswd otheruser` |
| Replace the API key | `sudo -u dkr nano /opt/dk-nfl-ranker/.env`, then run a forced build. |
| Pause scheduled builds | `sudo crontab -u dkr -r`. Rerun `setup.sh` to restore. |
| Certificate renewal | Automatic (certbot's systemd timer). Check with `sudo certbot renew --dry-run`. |

Schedule (US Eastern, DST handled): Wed 18:00, Thu 16:00, Fri 20:00, Sun 09:00, Sun 11:00.
- Cron ticks every 15 minutes. A run that fails retries on later ticks for up to an hour, at most 4 attempts.
- Locked slates are not rebuilt.

## 7. Rebuild button

The **Rebuild now** button sits under the banners. It fetches fresh FantasyPros data and rebuilds every slate that hasn't locked, which takes about 90 seconds.
- While a build runs, the page shows its progress. When the build finishes, the page reloads the new rankings and keeps your draft state.
- **Limits:**
  - one build at a time (a scheduled build blocks it too);
  - 10 minutes between button presses;
  - no parameters: it only runs `ranker.schedule --force`.
- **Backend:** `ranker/trigger.py`, run by systemd as `dkr` and listening on 127.0.0.1:8099. nginx exposes it behind the same password at `/api/status` (GET) and `/api/rebuild` (POST).
- **Cross-site protection:** POST requires an `X-DKR: rebuild` header and a same-site Origin, so another website can't reuse your saved password.
- **If the button doesn't appear:** the page can't reach `/api/status`. Check `systemctl status dk-nfl-ranker-trigger`.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Python 3.11+ required` | The OS is too old. Use Debian 12 or Ubuntu 24.04. |
| certbot fails | DNS doesn't point at this server yet, or port 80 is closed. Fix it, then `sudo certbot --nginx -d dfshub.capitaltechnologies.net --redirect`. |
| Red "Stale data" banner | The last build failed and the previous build is still shown. The reason is in `logs/build.log`. HTTP 401/403 from FantasyPros means a bad key; 429 or 5xx means FantasyPros-side trouble that will be retried. |
| "Could not load slate index" | No successful build yet. Run a forced build and read the log. |
| Build killed with no traceback | Out of memory. Add swap (step 2). |
| 403 on every page | The app directory isn't readable by nginx: `sudo chmod 755 /opt/dk-nfl-ranker /opt/dk-nfl-ranker/web /opt/dk-nfl-ranker/out`. |
| Old data after a build | Hard-refresh the page. nginx sends `Cache-Control: no-cache`, so this only happens with a caching proxy in between. |

## 9. What is exposed

- nginx serves only `web/` (the page), `out/` (built rankings and simulations) and the two `/api/` endpoints of the rebuild service, all behind basic auth.
- `.env`, `data/` (raw API responses), the code and the logs are not served.
- The API key is used only by the build job, never by the browser.
