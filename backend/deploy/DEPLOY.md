# UntilHome deploy (Korea server, isolated from Stock Insight)

Layout: /opt/untilhome/{site,backend,data} · API 127.0.0.1:18810 · vhost untilhome.floweropen.cloud

## User steps first
1. DNS: add A record `untilhome` -> Korea server public IP (Cloudflare DNS for floweropen.cloud).
2. Run the copy step with sudo on your server.

## Commands (via WebSSH; upload site/ + backend/ first via Files panel or scp)
    sudo mkdir -p /opt/untilhome/data
    sudo cp -r site backend /opt/untilhome/
    sudo chown -R www-data:www-data /opt/untilhome/data
    sudo cp backend/deploy/untilhome-api.service /etc/systemd/system/
    sudo systemctl daemon-reload && sudo systemctl enable --now untilhome-api
    curl -s http://127.0.0.1:18810/api/health
    sudo cp backend/deploy/nginx-untilhome.conf /etc/nginx/sites-available/untilhome
    sudo ln -s /etc/nginx/sites-available/untilhome /etc/nginx/sites-enabled/
    sudo nginx -t && sudo systemctl reload nginx
    sudo certbot --nginx -d untilhome.floweropen.cloud   # HTTPS + redirect
    curl -s https://untilhome.floweropen.cloud/api/health
    curl -s https://untilhome.floweropen.cloud/api/ledger/verify

## Rollback (touches nothing else)
    sudo rm /etc/nginx/sites-enabled/untilhome && sudo nginx -t && sudo systemctl reload nginx
    sudo systemctl disable --now untilhome-api
    # data kept at /opt/untilhome/data/untilhome.db; delete dir to fully remove
