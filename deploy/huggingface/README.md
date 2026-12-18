# Hosting on Hugging Face Spaces

The whole application runs as one **Docker Space**: a container that builds the React app in live mode
and serves it from the same FastAPI process as the API (`serve.py`), on port 7860. The browser sees one
origin, so there is no proxy and no CORS.

A Space is one long-running container, so the backend runs exactly as it does locally: the JSON job
table and the worker thread, with no extra storage, queue or time-limit layer.

| File | What it is |
|---|---|
| `Dockerfile` | Stage 1 builds `app/frontend` with `npm run build:live`; stage 2 installs the pinned Python dependencies and runs `uvicorn serve:app` as user 1000. |
| `serve.py` | `create_app(Settings(...))` with the deployed folders, plus the built frontend mounted at `/`. |
| `requirements.txt` | Pinned Python dependencies the backend was verified with, plus uvicorn. |
| `SPACE_README.md` | Becomes the Space's `README.md`; its front matter (`sdk: docker`, `app_port: 7860`) configures the Space. |
| `assemble.sh` | Builds the Space folder from this repository. |

## Limits on the free CPU Space

- 2 vCPU and 16 GB RAM, with no request time limit: long QAOA and ZNE runs finish rather than being cut at 300 s.
- The Space sleeps after 48 hours without visitors; the next visit starts it again (about a minute).
- The container disk is wiped on every restart or rebuild, and with it the job table and run results.
  Add persistent storage in the Space settings to keep them: `serve.py` then writes to `/data/app_runs`.
  Results are saved in the browser anyway (IndexedDB), so a restart loses only what was not opened.
- Runs from all visitors share one worker thread and run one at a time.

## Deploy

Needs a Hugging Face account and an access token with **write** access
(https://huggingface.co/settings/tokens). Create the Space once at https://huggingface.co/new-space
(SDK: **Docker**, template: Blank, hardware: CPU basic), then:

```sh
git clone https://huggingface.co/spaces/<user>/qcluster-lab /tmp/qcluster-lab-space   # password: the token
# results/ and data/raw/ are git-ignored: point at a checkout that has them, if this one does not.
QCLUSTER_RESULTS_FROM=../QCluster-Lab/results QCLUSTER_WDBC_FROM=../QCluster-Lab/data/raw/wdbc.data \
  deploy/huggingface/assemble.sh /tmp/qcluster-lab-space
cd /tmp/qcluster-lab-space
git add -A && git commit -m "Deploy QCluster Lab" && git push
```

The Space builds the image on push (about 5 minutes) and is then at
`https://<user>-qcluster-lab.hf.space`. `assemble.sh` keeps the clone's `.git` and replaces everything else.

Test the image locally first with
`docker build -t qcluster-hf /tmp/qcluster-lab-space && docker run -p 7860:7860 qcluster-hf`
and open http://localhost:7860.
