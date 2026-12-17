# Deploying dk-nfl-ranker on a Linux server

## 1. Requirements

| Item | Requirement |
|---|---|
| OS | Ubuntu 24.04 (or Debian 12). Ubuntu 22.04 ships Python 3.10 and is refused (3.11+ required). |
| RAM | 2 GB minimum. A build peaks at about 1.3 GB. With 1 GB, add swap (step 4). |
| CPU / disk | 1 vCPU is enough: a full build takes 70-90 s. About 1 GB of disk. |
| Access | root or sudo over SSH. |
| Network | Inbound 22, 80 and 443. Outbound HTTPS to api.fantasypros.com, the apt mirrors, PyPI, github.com and Let's Encrypt. |
| Domain | `dfshub.capitaltechnologies.net`, DNS at Hostinger. |
| Secrets | Your FantasyPros API key. |

## 2. DNS at Hostinger (domain side)

1. Find the server's public IPv4 address. On the server, run `curl -4 -s https://ifconfig.me; echo`. On a Hostinger VPS it is also shown on the VPS overview page.
2. In hPanel, go to **Domains > Domain portfolio**, choose `capitaltechnologies.net`, then **DNS / Nameservers > DNS records**. If the domain is attached to a Hostinger hosting plan, the same editor is under **Websites > (site) > Advanced > DNS Zone Editor**.
3. Check the nameservers on that page. Editing records in hPanel only works when the domain uses Hostinger's nameservers (`ns1.dns-parking.com` / `ns2.dns-parking.com`). If it points somewhere else (Cloudflare, for example), add the record there instead.
4. Delete any existing record named `dfshub` (A, AAAA or CNAME).
5. Add the record:

   | Type | Name | Points to | TTL |
   |---|---|---|---|
   | A | `dfshub` | the server's IPv4 address | 300 |

   Enter `dfshub` only, not the full name. Hostinger appends `.capitaltechnologies.net` itself.
6. Don't add an AAAA (IPv6) record unless the server has IPv6 and nginx listens on it. A wrong AAAA record makes certbot fail.
7. If the zone has a `CAA` record, it must allow `letsencrypt.org`. With no CAA records at all, nothing is needed.
8. Wait until the name resolves to the server. This usually takes minutes; Hostinger says up to 24 h. From any machine:

   ```bash
   dig +short dfshub.capitaltechnologies.net A      # must print the server IP
   ```

   Don't run the installer with `--tls` until this prints the right IP.

Nothing else is needed on the domain side: no hosting plan, no website, and no Hostinger SSL. The certificate comes from Let's Encrypt on the server.

## 3. Hostinger VPS firewall (only if the server is a Hostinger VPS)

hPanel has its own network firewall in front of the VPS. When a firewall group is active, it drops everything that isn't explicitly allowed.

1. Go to hPanel > **VPS** > your server > **Security > Firewall**.
2. If no firewall group is active, skip this section. Otherwise open the group's **...** menu > **Edit** and add these accept rules, SSH first so you don't lock yourself out:

   | Action | Protocol | Port | Source |
   |---|---|---|---|
   | Accept | TCP | 22 | Any |
   | Accept | TCP | 80 | Any |
   | Accept | TCP | 443 | Any |

3. Port 80 must stay open even with HTTPS: Let's Encrypt uses it for the certificate and renewals, and nginx uses it to redirect to HTTPS.
4. Do **not** open 8099. The rebuild service listens only on localhost.

The server's own firewall (ufw, step 4) applies as well; traffic must pass both.

## 4. Prepare the server

SSH in as root or a sudo user:

```bash
lsb_release -rs                      # must be 24.04 or newer; on 22.04 run: sudo do-release-upgrade
sudo apt update && sudo apt -y upgrade
sudo apt install -y git ufw

# OS firewall
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw --now enable

# Memory: under 2 GB total -> add 2 GB swap
free -h
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 5. Get the code

The repository is public, so no key or login is needed:

```bash
git clone -b ccr-e0c62a99-jmk1s4 https://github.com/schuylertraudt/dfs-hub.git ~/dfs-hub
cd ~/dfs-hub/dk-nfl-ranker
```

The clone is only a source copy. `setup.sh` installs the app to `/opt/dk-nfl-ranker`, and that copy is what runs. The API key and the site password never go into the repository: they are entered during setup and stored only on the server.

## 6. Run the installer

With the domain and HTTPS:

```bash
sudo deploy/setup.sh --domain dfshub.capitaltechnologies.net --user draft --tls --email you@example.com
```

Without a domain (plain HTTP on the server IP):

```bash
sudo deploy/setup.sh --user draft
```

It prompts for:
1. `FP_API_KEY`: your FantasyPros key. It is typed hidden and stored in `/opt/dk-nfl-ranker/.env` (mode 600, owner `dkr`).
2. `BP_API_KEY`: your BettingPros key (optional; Enter skips it and builds use FantasyPros only). Same file.
3. The site password for user `draft`, entered twice.

It then:
- installs nginx, the Python venv, cron and logrotate;
- creates the system user `dkr`;
- installs the nginx site, the TLS certificate (with `--tls`), the rebuild-button service (`dk-nfl-ranker-trigger`), the cron tick and log rotation;
- runs a first build (about 2 minutes).

Prompts not working: put both secrets in place yourself, then run the same setup command again. It skips a prompt when its file already exists.

```bash
sudo apt install -y nginx apache2-utils
sudo mkdir -p /opt/dk-nfl-ranker
sudo nano /opt/dk-nfl-ranker/.env              # FP_API_KEY=your_key_here, and optionally BP_API_KEY=your_bettingpros_key
sudo chmod 600 /opt/dk-nfl-ranker/.env
# leading space keeps the password out of shell history (Ubuntu default HISTCONTROL=ignoreboth)
 sudo htpasswd -B -c -b /etc/nginx/dk-nfl-ranker.htpasswd draft 'your-site-password'
```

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

## 7. Verify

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

## 8. Operating it

| Task | Command |
|---|---|
| Build now | The **Rebuild now** button on the page. From the shell: `sudo -u dkr bash -c 'cd /opt/dk-nfl-ranker && .venv/bin/python -m ranker.schedule --force'` (no cooldown) |
| Button service | `systemctl status dk-nfl-ranker-trigger`, `journalctl -u dk-nfl-ranker-trigger -n 50` |
| Watch a build | `tail -f /opt/dk-nfl-ranker/logs/build.log` |
| Watch the other settings combinations being computed | `tail -f /opt/dk-nfl-ranker/logs/variants.log` |
| Deploy new code | `cd ~/dfs-hub && git pull && sudo dk-nfl-ranker/deploy/setup.sh --domain dfshub.capitaltechnologies.net --user draft --no-build`. Key, password, data and certificate are kept. The nginx site is rewritten from the template and certbot re-applies the existing certificate. |
| Change the site password | `sudo htpasswd -B /etc/nginx/dk-nfl-ranker.htpasswd draft` |
| Add another user | `sudo htpasswd -B /etc/nginx/dk-nfl-ranker.htpasswd otheruser` |
| Replace the API key | `sudo -u dkr nano /opt/dk-nfl-ranker/.env`, then run a forced build. |
| Pause scheduled builds | `sudo crontab -u dkr -r`. Rerun `setup.sh` to restore. |
| Playoff seeds (after Week 18) | Set `playoffs.seeds` in `dk-nfl-ranker/contests/dk_playoff_best_ball.yaml` in the repo (`{BUF: 1, KC: 2, ...}`, all 14 teams), deploy, then **Rebuild now**. A change made under `/opt` is overwritten by the next deploy. |
| Playoff tournament prizes | Set `tournaments` in the same file from DK's contest details and `verified: true`, deploy, then **Rebuild now**. |
| Certificate renewal | Automatic (certbot's systemd timer). Check with `sudo certbot renew --dry-run`. |

Schedule (US Eastern, DST handled): Wed 18:00, Thu 16:00, Fri 20:00, Sun 09:00, Sun 11:00.
- Cron ticks every 15 minutes. A run that fails retries on later ticks for up to an hour, at most 4 attempts.
- Locked slates are not rebuilt.

## 9. Rebuild button

The **Rebuild now** button sits under the banners. It fetches fresh FantasyPros data (and BettingPros lines, within the daily call budget) and rebuilds every slate that hasn't locked, which takes about 5-8 minutes.
- While a build runs, the page shows its progress. When the build finishes, the page reloads the new rankings and keeps your draft state.
- **Limits:**
  - one build at a time (a scheduled build blocks it too);
  - 10 minutes between button presses;
  - no parameters: it only runs `ranker.schedule --force`.
- **Backend:** `ranker/trigger.py`, run by systemd as `dkr` and listening on 127.0.0.1:8099. nginx exposes it behind the same password at `/api/status` (GET), `/api/rebuild` (POST), `/api/adp` (POST, DK ADP upload) and `/api/variants` (POST, compute the other settings' lists).
- **Cross-site protection:** POST requires an `X-DKR` header naming the endpoint (`rebuild`, `adp`, `variants`) and a same-site Origin, so another website can't reuse your saved password.
- **If the button doesn't appear:** the page can't reach `/api/status`. Check `systemctl status dk-nfl-ranker-trigger`.

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Python 3.11+ required` | The OS is too old. Use Debian 12 or Ubuntu 24.04. |
| certbot fails | Usually DNS or port 80. Check that `dig +short dfshub.capitaltechnologies.net` prints this server's IP and that there is no stray AAAA record (step 2). Check that port 80 is open in ufw and in the Hostinger VPS firewall (step 3). Then run `sudo certbot --nginx -d dfshub.capitaltechnologies.net --redirect`. |
| Browser times out (no password prompt) | Ports 80/443 blocked: check `sudo ufw status` and the Hostinger VPS firewall. |
| Red "Stale data" banner | The last build failed and the previous build is still shown. The reason is in `logs/build.log`. HTTP 401/403 from FantasyPros means a bad key; 429 or 5xx means FantasyPros-side trouble that will be retried. |
| "Could not load slate index" | No successful build yet. Run a forced build and read the log. |
| Build killed with no traceback | Out of memory. Add swap (step 4). |
| 403 on every page | The app directory isn't readable by nginx: `sudo chmod 755 /opt/dk-nfl-ranker /opt/dk-nfl-ranker/web /opt/dk-nfl-ranker/out`. |
| Old data after a build | Hard-refresh the page. nginx sends `Cache-Control: no-cache`, so this only happens with a caching proxy in between. |

## 11. What is exposed

- nginx serves only `web/` (the page), `out/` (built rankings and simulations) and the `/api/` endpoints of the rebuild service, all behind basic auth.
- `.env`, `data/` (raw API responses), the code and the logs are not served.
- The API key is used only by the build job, never by the browser.
