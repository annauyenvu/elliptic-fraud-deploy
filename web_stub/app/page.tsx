"use client";
import { useState } from "react";

const DEFAULT_NODE = {
  features: {
    tx_value: 0.23,
    in_degree: 4,
    out_degree: 1,
    age_days: 12.0
  }
};

const DEFAULT_GRAPH = {
  x: [
    [0.23,4,1,12.0],
    [0.50,2,3,30.0],
    [0.05,1,0, 5.0]
  ],
  edge_index: [
    [0,1,1,2],
    [1,2,0,0]
  ]
};

export default function Home() {
  const [mode, setMode] = useState<"node"|"graph">("node");
  const [payload, setPayload] = useState(JSON.stringify(DEFAULT_NODE, null, 2));
  const [resp, setResp] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  const submit = async () => {
    setLoading(true);
    const r = await fetch("/api/score", { method: "POST", headers: { "Content-Type": "application/json" }, body: payload });
    const json = await r.json();
    setResp(json);
    setLoading(false);
  };

  const switchMode = (m: "node"|"graph") => {
    setMode(m);
    setPayload(JSON.stringify(m==="node" ? DEFAULT_NODE : DEFAULT_GRAPH, null, 2));
    setResp(null);
  };

  return (
    <main className="p-6 max-w-4xl mx-auto">
      <h1 className="text-2xl font-semibold">Elliptic Fraud Scorer</h1>
      <div className="mt-3 flex gap-2">
        <button className={`px-3 py-1 rounded border ${mode==="node"?"bg-black text-white":""}`} onClick={()=>switchMode("node")}>Node mode</button>
        <button className={`px-3 py-1 rounded border ${mode==="graph"?"bg-black text-white":""}`} onClick={()=>switchMode("graph")}>Graph mode</button>
      </div>

      <p className="text-sm text-gray-600 mt-3">
        Edit JSON payload below. <b>Node mode</b> uses {"{"features":{...}}"}.
        <b> Graph mode</b> uses {"{"x": [[...],...], "edge_index": [[...],[...]]}"} with row indices into <code>x</code>.
      </p>

      <textarea className="mt-3 w-full h-80 font-mono border rounded p-3"
        value={payload} onChange={e=>setPayload(e.target.value)} />

      <button onClick={submit} disabled={loading} className="mt-3 px-4 py-2 rounded bg-black text-white">
        {loading ? "Scoring..." : "Score"}
      </button>

      {resp && <pre className="mt-4 bg-gray-100 p-3 rounded text-sm overflow-auto">{JSON.stringify(resp, null, 2)}</pre>}
    </main>
  );
}
