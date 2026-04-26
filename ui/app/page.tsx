"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

const LOCATIONS = [
  "SITE-A1",
  "SITE-A2",
  "SITE-B1",
  "SITE-B2",
  "SITE-C1",
  "SITE-C2",
];

const PPE_KEYS = ["helmet", "vest", "gloves"] as const;

type Alert = {
  missing: string[];
  location_id: string;
  timestamp: string;
};

type CheckResponse = {
  ppe_status: Record<string, boolean>;
  alerts: Alert[];
  location_id: string;
};

export default function Home() {
  const [location, setLocation] = useState<string>("SITE-A1");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<CheckResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [log, setLog] = useState<Alert[]>([]);

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setPreviewUrl(URL.createObjectURL(file));
    setLoading(true);
    const buf = await file.arrayBuffer();
    const b64 = btoa(String.fromCharCode(...new Uint8Array(buf)));
    const res = await fetch(`${API}/check`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_b64: b64, location_id: location }),
    });
    const data: CheckResponse = await res.json();
    setResult(data);
    if (data.alerts.length) {
      setLog((prev) => [...data.alerts, ...prev].slice(0, 50));
    }
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">PPE Compliance Detection</h1>
      <p className="opacity-70 mb-6">
        Multi-label per-worker PPE check on synthetic frames. Production
        reference: YOLOv8 + edge deploy + RTSP.
      </p>

      <div className="flex flex-wrap items-center gap-3">
        <label className="text-sm">Location:</label>
        <select
          value={location}
          onChange={(e) => setLocation(e.target.value)}
          className="border rounded px-2 py-1 text-sm"
        >
          {LOCATIONS.map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>
        <label className="inline-block rounded-xl border px-4 py-2 cursor-pointer hover:bg-gray-50">
          <input
            type="file"
            accept="image/*"
            onChange={onUpload}
            className="hidden"
          />
          Upload worker frame
        </label>
        {loading && <span className="text-sm opacity-70">Checking...</span>}
      </div>

      {previewUrl && (
        <figure className="mt-6 max-w-xs">
          <figcaption className="text-xs uppercase opacity-60 mb-1">
            Frame
          </figcaption>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src={previewUrl}
            alt="frame"
            className="w-full border rounded-xl"
          />
        </figure>
      )}

      {result && (
        <section className="mt-8 grid grid-cols-3 gap-3 max-w-md">
          {PPE_KEYS.map((k) => {
            const ok = result.ppe_status[k];
            return (
              <div
                key={k}
                className={`rounded-2xl border px-4 py-3 ${
                  ok
                    ? "bg-green-50 border-green-300 text-green-900"
                    : "bg-red-50 border-red-300 text-red-900"
                }`}
              >
                <div className="text-xs uppercase opacity-70">{k}</div>
                <div className="text-lg font-semibold mt-1">
                  {ok ? "OK" : "MISSING"}
                </div>
              </div>
            );
          })}
        </section>
      )}

      <section className="mt-10">
        <h2 className="text-xl font-semibold mb-2">Alert log</h2>
        {log.length === 0 ? (
          <p className="text-sm opacity-60">No alerts yet.</p>
        ) : (
          <table className="w-full border rounded-xl overflow-hidden text-sm">
            <thead className="bg-gray-50">
              <tr>
                <th className="text-left px-3 py-2">When</th>
                <th className="text-left px-3 py-2">Location</th>
                <th className="text-left px-3 py-2">Missing</th>
              </tr>
            </thead>
            <tbody>
              {log.map((a, i) => (
                <tr key={i} className="border-t">
                  <td className="px-3 py-2 font-mono text-xs">
                    {new Date(a.timestamp).toLocaleString()}
                  </td>
                  <td className="px-3 py-2">{a.location_id}</td>
                  <td className="px-3 py-2 text-red-700">
                    {a.missing.join(", ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}
