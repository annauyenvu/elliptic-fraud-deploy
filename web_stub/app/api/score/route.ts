export async function POST(req: Request) {
  try {
    const body = await req.json();
    const r = await fetch(process.env.HF_ENDPOINT_URL!, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${process.env.HF_TOKEN}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify(body)
    });
    const data = await r.json();
    return new Response(JSON.stringify(data), { status: r.ok ? 200 : 500 });
  } catch (e: any) {
    return new Response(JSON.stringify({ error: e.message }), { status: 500 });
  }
}
