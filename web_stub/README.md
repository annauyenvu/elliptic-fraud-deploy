# Web Stub (Next.js + API Route)
- Switch between **Node mode** and **Graph mode** payloads.
- The API route forwards JSON to your Hugging Face Inference Endpoint.

## Dev
```bash
cd web_stub
npm i
npm run dev
```

## Env
Create `.env.local` with:
```
HF_ENDPOINT_URL=YOUR_ENDPOINT_URL
HF_TOKEN=hf_your_token
```
