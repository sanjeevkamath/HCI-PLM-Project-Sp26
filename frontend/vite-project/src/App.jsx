import React, { useMemo, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";
import "./App.css";

function diffColor(value, maxAbs) {
  const safeMax = maxAbs || 1e-6;
  const normalized = Math.max(-1, Math.min(1, value / safeMax));

  // negative = blue, zero = white, positive = red
  if (normalized < 0) {
    const t = Math.abs(normalized);
    const r = Math.round(255 - t * 120);
    const g = Math.round(255 - t * 120);
    const b = 255;
    return `rgb(${r}, ${g}, ${b})`;
  } else {
    const t = normalized;
    const r = 255;
    const g = Math.round(255 - t * 120);
    const b = Math.round(255 - t * 120);
    return `rgb(${r}, ${g}, ${b})`;
  }
}

function Heatmap({ data = [], mutationPosition }) {
  if (!data.length) {
    return <div className="empty-box">Run analysis to see mutation difference heatmap</div>;
  }

  const size = data.length;
  const maxAbs = Math.max(...data.flat().map((v) => Math.abs(v)), 0.0001);
  const cellSize = size > 40 ? 12 : 15;

  return (
    <div className="heatmap-wrapper">
      <div
        className="heatmap-grid"
        style={{
          gridTemplateColumns: `28px repeat(${size}, ${cellSize}px)`,
          gridTemplateRows: `28px repeat(${size}, ${cellSize}px)`,
        }}
      >
        <div className="corner-cell" />

        {Array.from({ length: size }).map((_, col) => (
          <div
            key={`top-${col}`}
            className={`axis-cell top-axis-cell ${col + 1 === mutationPosition ? "axis-cell-mut" : ""}`}
          >
            {col + 1}
          </div>
        ))}

        {data.map((row, i) => (
          <React.Fragment key={i}>
            <div className={`axis-cell ${i + 1 === mutationPosition ? "axis-cell-mut" : ""}`}>
              {i + 1}
            </div>

            {row.map((val, j) => (
              <div
                key={`${i}-${j}`}
                className="heatmap-cell"
                title={`Residue ${i + 1} ↔ Residue ${j + 1} | ΔScore: ${val.toFixed(4)}`}
                style={{
                  width: `${cellSize}px`,
                  height: `${cellSize}px`,
                  backgroundColor: diffColor(val, maxAbs),
                }}
              />
            ))}
          </React.Fragment>
        ))}
      </div>

      <div className="legend">
        <span>Decreased</span>
        <div className="legend-bar-diff" />
        <span>Increased</span>
      </div>
    </div>
  );
}

function ImportanceChart({ sequence = "", importance = [], mutationPosition }) {
  const data = useMemo(() => {
    return importance.map((v, i) => ({
      label: `${sequence[i] || ""}${i + 1}`,
      value: Number(v),
      pos: i + 1,
    }));
  }, [importance, sequence]);

  if (!data.length) {
    return <div className="empty-box">Run analysis to see residue importance</div>;
  }

  return (
    <div className="chart-box">
      <ResponsiveContainer width="100%" height={360}>
        <BarChart data={data} margin={{ top: 20, right: 20, left: 0, bottom: 60 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="label"
            angle={-50}
            textAnchor="end"
            interval={0}
            height={70}
            fontSize={11}
          />
          <YAxis domain={[0, 1]} />
          <Tooltip />
          <ReferenceLine
            x={data.find((d) => d.pos === mutationPosition)?.label}
            stroke="red"
            strokeDasharray="5 5"
          />
          <Bar dataKey="value" fill="#4F81BD" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function App() {
  const [sequence, setSequence] = useState("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ");
  const [position, setPosition] = useState("5");
  const [from, setFrom] = useState("A");
  const [to, setTo] = useState("F");
  const [mode, setMode] = useState("heatmap");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function runAnalysis() {
    setError("");
    setLoading(true);

    try {
      const res = await fetch("http://127.0.0.1:5000/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence,
          position: Number(position),
          from,
          to,
          mode,
        }),
      });

      if (!res.ok) {
        throw new Error("Backend request failed");
      }

      const data = await res.json();

      setResult({
        ...data,
        sequence,
        position: Number(position),
        from,
        to,
        mode,
      });
    } catch (e) {
      setError("Failed to connect to backend");
    }

    setLoading(false);
  }

  return (
    <div className="page">
      <div className="app-shell">
        <div className="title-wrap">
          <h1 className="title"> Mutation Explorer</h1>
          <p className="subtitle">See how a single amino acid change reshapes your protein</p>
      </div>

        <div className="main-grid">
          <div className="panel input-panel">
            <h2>Input</h2>

            <label className="label">Protein Sequence</label>
            <textarea
              value={sequence}
              onChange={(e) => setSequence(e.target.value.toUpperCase())}
              className="sequence-box"
            />

            <div className="mutation-row">
              <div className="input-group">
                <label className="label">From</label>
                <input value={from} onChange={(e) => setFrom(e.target.value.toUpperCase())} maxLength={1} />
              </div>

              <div className="input-group">
                <label className="label">Position</label>
                <input value={position} onChange={(e) => setPosition(e.target.value)} type="number" />
              </div>

              <div className="input-group">
                <label className="label">To</label>
                <input value={to} onChange={(e) => setTo(e.target.value.toUpperCase())} maxLength={1} />
              </div>
            </div>

            <div className="controls-row">
              <div className="select-group">
                <label className="label">Visualization</label>
                <select value={mode} onChange={(e) => setMode(e.target.value)}>
                  <option value="heatmap">Attention Difference Heatmap</option>
                  <option value="importance">Residue Importance</option>
                </select>
              </div>

              <button className="analyze-btn" onClick={runAnalysis}>
                {loading ? "Running..." : "Analyze"}
              </button>
            </div>

            <div className="mutation-tag">
              Mutation:{" "}
              {result
                ? `${result.from} → ${result.to} at position ${result.position}`
                : `${from} → ${to} at position ${position}`}
            </div>

            {error && <div className="error-text">{error}</div>}
          </div>

          <div className="right-column">
            <div className="panel">
              <h2>Visualization</h2>
              {result?.mode === "importance" ? (
                <ImportanceChart
                  sequence={result?.sequence}
                  importance={result?.importance}
                  mutationPosition={result?.position}
                />
              ) : (
                <Heatmap
                  data={result?.contacts}
                  mutationPosition={result?.position}
                />
              )}
            </div>

            <div className="panel">
              <h2>Explanation</h2>
              <p className="explanation-text">
                {result?.explanation || "Run analysis to see explanation."}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}