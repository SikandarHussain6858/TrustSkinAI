# TrustSkin AI — Full-Stack Deployment Guide (HF Spaces + Vercel)

This guide deploys TrustSkin AI for **\$0/month** with a decoupled production architecture:
1. **Model Weights (`~135 MB`)** → Hosted on **Hugging Face Hub** (free)
2. **FastAPI Docker Backend (`backend/`)** → Deployed on **Hugging Face Spaces (Docker SDK — 16 GB RAM free)**
3. **Next.js Frontend (`frontend/`)** → Deployed on **Vercel (free)**

---

## Step 1 — Upload the 4 Trained Checkpoints to Hugging Face Hub (~2 min)

Create a free public model repo on Hugging Face (e.g., `<your-hf-username>/trustskin-ai-weights`), then upload the 4 checkpoints from your local `checkpoints/` folder:

```powershell
pip install huggingface-hub
huggingface-cli login
huggingface-cli repo create trustskin-ai-weights --type model

huggingface-cli upload <your-hf-username>/trustskin-ai-weights checkpoints/abl_r3s_resnet_sqrtw_aug_best.pt abl_r3s_resnet_sqrtw_aug_best.pt
huggingface-cli upload <your-hf-username>/trustskin-ai-weights checkpoints/r3s_seed43_best.pt r3s_seed43_best.pt
huggingface-cli upload <your-hf-username>/trustskin-ai-weights checkpoints/r3s_seed44_best.pt r3s_seed44_best.pt
huggingface-cli upload <your-hf-username>/trustskin-ai-weights checkpoints/baseline_cnn_best.pt baseline_cnn_best.pt
```

---

## Step 2 — Deploy FastAPI Backend on Hugging Face Spaces (~4 min)

1. Go to https://huggingface.co/new-space and create a new Space:
   - **Name:** `trustskin-ai-api`
   - **SDK:** **Docker** (Blank template)
   - **Hardware:** `CPU basic (2 vCPU, 16 GB RAM — Free)`
2. In your Space's **Settings → Variables and secrets**, add:
   - `HF_MODEL_REPO` = `<your-hf-username>/trustskin-ai-weights`
   - `ALLOWED_ORIGINS` = `https://<your-vercel-app>.vercel.app,http://localhost:3000`
3. Push the repository files to your HF Space (with `backend/Dockerfile` copied as root `Dockerfile` in the Space):
   ```powershell
   git clone https://huggingface.co/spaces/<your-hf-username>/trustskin-ai-api ../trustskin-hf-space
   Copy-Item backend\Dockerfile ..\trustskin-hf-space\Dockerfile
   Copy-Item -Recurse backend ..\trustskin-hf-space\backend
   Copy-Item -Recurse src ..\trustskin-hf-space\src
   cd ..\trustskin-hf-space
   git add .
   git commit -m "Deploy TrustSkin AI FastAPI backend"
   git push
   ```
4. Once built, verify your live backend at:
   - `https://<your-hf-username>-trustskin-ai-api.hf.space/health`
   - `https://<your-hf-username>-trustskin-ai-api.hf.space/docs` (Interactive Swagger UI)

---

## Step 3 — Deploy Next.js Frontend on Vercel (~2 min)

1. Go to https://vercel.com/new and import `SikandarHussain6858/TrustSkinAI`.
2. Set **Root Directory** to `frontend`.
3. Add Environment Variable:
   - `NEXT_PUBLIC_API_URL` = `https://<your-hf-username>-trustskin-ai-api.hf.space`
4. Click **Deploy**! Vercel builds Next.js automatically and gives you a live HTTPS URL (`https://trustskin-ai.vercel.app`).
5. Copy your Vercel URL back into `ALLOWED_ORIGINS` in your HF Space settings if you want strict CORS.

---

## Running Full-Stack Locally

Terminal 1 (FastAPI Backend on port `7860`):
```powershell
$env:PYTHONPATH="src;backend"
C:\Users\DELL\AppData\Local\Python\pythoncore-3.14-64\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Terminal 2 (Next.js Frontend on port `3000`):
```powershell
cd frontend
npm install
npm run dev
```
Open **http://localhost:3000** for the web app and **http://localhost:7860/docs** for Swagger API docs!
