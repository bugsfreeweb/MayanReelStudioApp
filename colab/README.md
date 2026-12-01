# Running the studio's GPU sidecars in Google Colab

`mayanreel_colab.ipynb` starts the studio's own three sidecars — Shruti (captions), LaMa fill, OmniVoice — inside a Colab
session and prints the URLs to paste into **Settings ▸ Providers**:

| Sidecar | Port | What it does in the app |
|---|---|---|
| `shruti-server.py` | 8095 | Bengali / Hindi / Urdu transcription, ~30 MB of weights, no download in the app |
| `text-inpaint-server.py` | 8092 | Model fill for burned-in text removal (11.8 s/frame measured on a 4-core CPU) |
| `omnivoice_server.py` | 8093 | Bengali narration |

Open it in Colab: <https://colab.research.google.com/github/bugsfreeweb/MayanReelStudioApp/blob/main/colab/mayanreel_colab.ipynb>

**Read this first.** These are the same files the app runs locally, with no authentication, so they are only safe behind
something that does authenticate — a Colab session proxy is that something. A Colab session is not a server: it ends when
the tab closes, a managed runtime may not host media publicly, and the URL is scoped to your session and dies with it.

The app needs no change to use them: paste the printed URL into the matching provider row (`local-asr-shruti` for captions),
because every local adapter takes a pasted address before the catalogue default.
