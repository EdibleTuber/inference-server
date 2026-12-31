# Deploying the manager

How to get merged changes onto the running server. For a first install, see
[Quick Start](../README.md#quick-start) in the README.

## The commands

On this host, `/mnt/secondary/inference-server-wt-deploy` is a checkout kept for
deploying. No branch is worked on there, so it is safe to move to the latest `main`:

```bash
REPO=/mnt/secondary/inference-server-wt-deploy

git -C $REPO fetch origin
git -C $REPO switch --detach origin/main
$REPO/scripts/deploy-manager.sh --check    # optional: shows what would change
sudo $REPO/scripts/deploy-manager.sh
```

Any clean checkout of this repo works, including a git worktree. Set `REPO` to it.

The last command restarts the manager. It finishes the requests in progress first,
but only for up to 90 seconds; anything longer is cut off. New requests from PAL,
PARE and other clients fail until it is back, so deploy when they are idle. The
model servers keep running, so no model has to be reloaded.

## What the script does

`sudo scripts/deploy-manager.sh`, in order:

1. Refuses a checkout with uncommitted changes.
2. Compares the deployed files with the checkout, and validates the model profiles.
3. Stops here if everything already matches, without restarting anything.
4. Runs the test suite as your own user. A failure stops the deploy.
5. Installs `manager/*.py`, the model profiles and the Strata run configs. A profile
   or run config that is no longer in the repo is removed from the server.
6. Reinstalls the Python packages, if the requirements changed.
7. Writes the commit to `/opt/llama/manager/DEPLOYED_FROM`.
8. Restarts `llama-manager`, waits for it to answer, and prints each slot's model.

| Exit code | Meaning |
|---|---|
| 0 | Deployed and healthy, or nothing to do |
| 1 | `--check` found differences, the script needs `sudo`, or the manager did not come back |
| 2 | Not a git checkout |
| 3 | Uncommitted changes, or profiles that were never committed |
| 4 | The test suite failed; nothing was installed |
| 5 | A profile is invalid; nothing was installed |

`--check` exits 1 when there is something to deploy. That is not an error.

## Checking it worked

```bash
cat /opt/llama/manager/DEPLOYED_FROM                           # the commit that is installed
sudo /mnt/secondary/inference-server-wt-deploy/scripts/deploy-manager.sh --verify
journalctl -u llama-manager -n 40 --no-pager                   # if it did not come back
```

After every restart the manager rescans the document collections in the background.
Search works during the scan.

## What the script does not deploy

These are installed by hand, because they hold settings for this host.

**The embedding service**, after a change to `systemd/llama-embeddings.service`:

```bash
sudo cp $REPO/systemd/llama-embeddings.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl restart llama-embeddings
```

**Any other unit file**: compare it with the installed one before copying, because
the installed one may hold changes that were never committed:

```bash
diff /etc/systemd/system/llama-server-egpu.service $REPO/systemd/llama-server-egpu.service
```

> **Do not copy `llama-server-egpu.service` over the installed one while they
> differ on `ExecStart`.** The installed unit runs a newer llama.cpp build that the
> egpu models need. The unit in the repo still names `/opt/llama/bin/llama-server`.

**Settings in `/etc/llama/`** (`manager.env`, `collections.json`, the slots' env
files): edit them in place, then restart the service that reads them. For
`manager.env` and `collections.json` that is `sudo systemctl restart llama-manager`.

**`scripts/slot-exec`**, which starts the main slot's engine. The new copy is used
from the next model swap:

```bash
sudo install -m 755 -o root -g root $REPO/scripts/slot-exec /opt/llama/bin/slot-exec
```

**Strata itself**: `scripts/install-strata.sh`. Its header explains the arguments.

## Going back

Deploy the older commit the same way. `DEPLOYED_FROM` names the current one, so note
it before you deploy:

```bash
git -C $REPO switch --detach <older commit>
sudo $REPO/scripts/deploy-manager.sh
```

This also puts back that commit's model profiles and Strata run configs.

If the index format changed in between (`SCHEMA_VERSION` in `manager/vectordb.py`),
the older manager refuses the newer index: chat works, but every `/collections`
request answers 503. Move the index aside and the manager builds a new one. These
commands have not been tried on this host:

```bash
sudo systemctl stop llama-manager
sudo mv /opt/llama/data/skills.db /opt/llama/data/skills.db.newer
sudo systemctl start llama-manager
```
