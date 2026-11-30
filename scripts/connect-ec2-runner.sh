#!/usr/bin/env bash
# Run from the Mac that already trusts the EC2 SSH host key.
set -euo pipefail
repo=ajithreddy1234/ModelServe
target=${EC2_TARGET:-ubuntu@ec2-16-178-228-78.ap-southeast-2.compute.amazonaws.com}
key=${EC2_KEY:-$HOME/Downloads/modelserve.pem}
remote=(ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o IdentitiesOnly=yes -i "$key" "$target")
"${remote[@]}" 'test "$(uname -m)" = x86_64 && test -s ~/modelserve/.env && sudo -n docker info >/dev/null'
online() {
  gh api "repos/$repo/actions/runners" --jq '[.runners[] | select(.status=="online" and any(.labels[]; .name=="modelserve-ec2"))] | length' | grep -qx 1
}
if ! online; then
  version=$(gh api repos/actions/runner/releases/latest --jq '.tag_name | ltrimstr("v")')
  [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
  if "${remote[@]}" 'test -f ~/modelserve-runner/.runner'; then
    "${remote[@]}" 'cd ~/modelserve-runner && sudo -n ./svc.sh start'
  else
    "${remote[@]}" "set -e; mkdir -p ~/modelserve-runner; cd ~/modelserve-runner; curl -fsSL https://github.com/actions/runner/releases/download/v$version/actions-runner-linux-x64-$version.tar.gz | tar xz"
    gh api -X POST "repos/$repo/actions/runners/registration-token" --jq .token |
      "${remote[@]}" 'set -e; read -r token; cd ~/modelserve-runner; ./config.sh --unattended --url https://github.com/ajithreddy1234/ModelServe --token "$token" --labels modelserve-ec2 --name modelserve-ec2; sudo -n ./svc.sh install; sudo -n ./svc.sh start'
  fi
fi
for attempt in {1..20}; do
  if online; then
    gh variable set DEPLOY_EC2 --repo "$repo" --body true
    gh workflow run ci.yml --repo "$repo" --ref main
    exit 0
  fi
  sleep 3
done
echo 'Runner did not come online. Check ~/modelserve-runner on EC2.' >&2
exit 1
