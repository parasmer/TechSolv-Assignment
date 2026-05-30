"use client";

import React, { useState, useEffect } from "react";

interface VideoStats {
  video_id: string;
  creator: string;
  follower_count: number;
  views: number;
  likes: number;
  comments: number;
  duration: number;
  engagement_rate: number;
}

interface Message {
  role: "user" | "bot";
  text: string;
}

export default function Home() {
  const [ytUrl, setYtUrl] = useState("");
  const [igUrl, setIgUrl] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [isChatStreaming, setIsChatStreaming] = useState(false);
  
  // Initializing as an empty object instead of null to prevent Hydration & TS errors
  const [metadata, setMetadata] = useState<Record<string, VideoStats>>({});
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputMessage, setInputMessage] = useState("");

  // Hydration safety check
  const [isMounted, setIsMounted] = useState(false);
  useEffect(() => {
    setIsMounted(true);
  }, []);

  const handleIngestion = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsProcessing(true);

    try {
      await fetch("http://localhost:8000/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ youtube_url: ytUrl, instagram_url: igUrl }),
      });

      // 8-second delay to ensure local CPU finishes the ChromaDB embeddings
      await new Promise((resolve) => setTimeout(resolve, 8000));

      const metaRes = await fetch("http://localhost:8000/api/metadata");
      const metaData = await metaRes.json();
      setMetadata(metaData);
    } catch (err) {
      console.error("Error setting up processing flow:", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleSendMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    
    // Lock the function so it CANNOT double-fire
    if (!inputMessage.trim() || isChatStreaming) return;

    setIsChatStreaming(true);
    const userMsg: Message = { role: "user", text: inputMessage };
    
    // Group the message appending to safely prepare the UI
    setMessages((prev) => [...prev, userMsg, { role: "bot", text: "" }]);
    setInputMessage("");

    try {
      const response = await fetch("http://localhost:8000/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: userMsg.text, history: [] }),
      });

      if (!response.body) return;
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = ""; // Catch split data chunks

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        
        // Keep the last incomplete chunk in the buffer for the next loop cycle
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            const token = line.replace("data: ", "");
            setMessages((prev) => {
              const updated = [...prev];
              const lastIdx = updated.length - 1;
              if (lastIdx >= 0) {
                updated[lastIdx] = {
                  ...updated[lastIdx],
                  text: updated[lastIdx].text + token
                };
              }
              return updated;
            });
          }
        }
      }
    } catch (err) {
      console.error("Failed downstream chat sync pipeline:", err);
    } finally {
      setIsChatStreaming(false); // Unlock the chat when finished
    }
  };

  if (!isMounted) return null; // Prevent server-client HTML mismatch

  return (
    <main suppressHydrationWarning style={{ padding: "2rem", fontFamily: "sans-serif", background: "#0f172a", color: "#f8fafc", minHeight: "100vh" }}>
      <h1 style={{ marginBottom: "1.5rem" }}>Creator RAG Optimization Hub</h1>
      
      <form onSubmit={handleIngestion} style={{ background: "#1e293b", padding: "1.5rem", borderRadius: "8px", marginBottom: "2rem" }}>
        <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", marginBottom: "1rem" }}>
          <input
            type="text"
            placeholder="YouTube Video URL (Video A)"
            value={ytUrl}
            onChange={(e) => setYtUrl(e.target.value)}
            style={{ flex: 1, padding: "0.75rem", borderRadius: "4px", border: "1px solid #475569", background: "#334155", color: "#fff" }}
            required
          />
          <input
            type="text"
            placeholder="Instagram Reel URL (Video B)"
            value={igUrl}
            onChange={(e) => setIgUrl(e.target.value)}
            style={{ flex: 1, padding: "0.75rem", borderRadius: "4px", border: "1px solid #475569", background: "#334155", color: "#fff" }}
            required
          />
        </div>
        <button type="submit" disabled={isProcessing} style={{ padding: "0.75rem 1.5rem", background: "#2563eb", color: "#fff", border: "none", borderRadius: "4px", cursor: "pointer", opacity: isProcessing ? 0.7 : 1 }}>
          {isProcessing ? "Analyzing Performance Vectors..." : "Ingest Channels"}
        </button>
      </form>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "2rem" }}>
        
        <div>
          <h2 style={{ marginBottom: "1rem" }}>Video Content Dashboards</h2>
          <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
            {(["A", "B"] as const).map((id) => {
              const data = metadata[id];
              return (
                <div key={id} style={{ background: "#1e293b", padding: "1.5rem", borderRadius: "8px", borderLeft: id === "A" ? "4px solid #22c55e" : "4px solid #eab308" }}>
                  <h3>Video {id} {data ? `(${data.creator})` : ""}</h3>
                  {data ? (
                    <ul style={{ listStyle: "none", padding: 0, marginTop: "0.5rem" }}>
                      <li><strong>Computed Engagement:</strong> {data.engagement_rate.toFixed(2)}%</li>
                      <li><strong>Total Impressions (Views):</strong> {data.views.toLocaleString()}</li>
                      <li><strong>Audience Footprint:</strong> {data.follower_count.toLocaleString()} followers</li>
                    </ul>
                  ) : (
                    <p style={{ color: "#94a3b8", fontStyle: "italic" }}>Awaiting active pipeline ingestion telemetry...</p>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        <div style={{ background: "#1e293b", borderRadius: "8px", padding: "1.5rem", display: "flex", flexDirection: "column", height: "500px" }}>
          <h2 style={{ marginBottom: "1rem" }}>Comparative Optimization Chat</h2>
          <div style={{ flex: 1, overflowY: "auto", background: "#0f172a", padding: "1rem", borderRadius: "4px", marginBottom: "1rem" }}>
            {messages.map((m, idx) => (
              <div key={idx} style={{ marginBottom: "1rem", textAlign: m.role === "user" ? "right" as const : "left" as const }}>
                <span style={{ display: "inline-block", padding: "0.5rem 1rem", borderRadius: "6px", background: m.role === "user" ? "#2563eb" : "#334155" }}>
                  {m.text}
                </span>
              </div>
            ))}
          </div>
          
          <form onSubmit={handleSendMessage} style={{ display: "flex", gap: "0.5rem", marginTop: "1rem", width: "100%" }}>
            <input
              type="text"
              placeholder="Ask about hooks, duration comparison, or strategy..."
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              style={{ flex: 1, padding: "0.75rem", borderRadius: "4px", border: "1px solid #475569", background: "#334155", color: "#fff" }}
              disabled={isChatStreaming}
            />
            <button 
              type="submit" 
              style={{ padding: "0.75rem 1.5rem", background: "#22c55e", color: "#fff", border: "none", borderRadius: "4px", cursor: isChatStreaming ? "not-allowed" : "pointer", opacity: isChatStreaming ? 0.5 : 1 }}
              disabled={isChatStreaming}
            >
              {isChatStreaming ? "Querying..." : "Query"}
            </button>
          </form>
        </div>

      </div>
    </main>
  );
}