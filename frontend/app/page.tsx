"use client"

import { useState, useRef, useEffect } from "react"
import { Upload, Send, Download, Trash2 } from "lucide-react"
import { AuroraHero } from "@/components/ui/aurora-hero"
import { LiquidMetalButton } from "@/components/ui/liquid-metal"

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:5000"
const HISTORY_KEY = "ai-data-analyst-history"

interface UploadInfo {
  filename: string
  rows: number
  columns: string[]
}

interface AskResult {
  answer: string
  model_used?: string
  chart_image?: string
  cached?: boolean
}

interface HistoryEntry extends AskResult {
  id: string
  question: string
  timestamp: number
}

export default function Home() {
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [uploadInfo, setUploadInfo] = useState<UploadInfo | null>(null)
  const [uploading, setUploading] = useState(false)
  const [question, setQuestion] = useState("")
  const [asking, setAsking] = useState(false)
  const [history, setHistory] = useState<HistoryEntry[]>([])
  const [error, setError] = useState<string | null>(null)

  // Load saved history on first render
  useEffect(() => {
    try {
      const saved = localStorage.getItem(HISTORY_KEY)
      if (saved) setHistory(JSON.parse(saved))
    } catch {
      // ignore corrupt/missing storage
    }
  }, [])

  // Persist history any time it changes
  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(history))
    } catch {
      // storage full or unavailable — history still works in-memory this session
    }
  }, [history])

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]
    if (!file) return

    setUploading(true)
    setError(null)

    try {
      const formData = new FormData()
      formData.append("file", file)
      const res = await fetch(`${API_BASE}/upload`, {
        method: "POST",
        body: formData,
        credentials: "include", // send/receive the session cookie so the backend knows who you are
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || "Upload failed")
      setUploadInfo(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed")
    } finally {
      setUploading(false)
    }
  }

  async function handleAsk() {
    if (!question.trim()) return
    const askedQuestion = question
    setAsking(true)
    setError(null)

    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: askedQuestion }),
        credentials: "include",
      })
      const data: AskResult = await res.json()
      if (!res.ok) throw new Error((data as { error?: string }).error || "Request failed")

      const entry: HistoryEntry = {
        ...data,
        id: `${Date.now()}-${Math.random().toString(36).slice(2)}`,
        question: askedQuestion,
        timestamp: Date.now(),
      }
      setHistory((prev) => [entry, ...prev])
      setQuestion("")
    } catch (err) {
      setError(err instanceof Error ? err.message : "Request failed")
    } finally {
      setAsking(false)
    }
  }

  function handleExport() {
    window.open(`${API_BASE}/export`, "_blank")
  }

  function clearHistory() {
    setHistory([])
    localStorage.removeItem(HISTORY_KEY)
  }

  return (
    <main className="min-h-screen bg-black">
      <AuroraHero title="AI Data Analyst" className="min-h-[320px]" />

      <div className="max-w-3xl mx-auto px-6 py-12 space-y-8">
        {/* Upload section */}
        <section className="space-y-3">
          <h2 className="text-white/80 text-sm font-medium uppercase tracking-wide">
            1. Upload your data
          </h2>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,.xlsx,.xls"
            className="hidden"
            onChange={handleFileChange}
          />
          <LiquidMetalButton
            icon={<Upload className="w-4 h-4" />}
            metalConfig={{ colorBack: "#3b82f6", colorTint: "#93c5fd" }}
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
          >
            {uploading ? "Uploading..." : "Choose CSV / Excel file"}
          </LiquidMetalButton>

          {uploadInfo && (
            <div className="text-white/70 text-sm bg-white/5 rounded-lg p-4 border border-white/10">
              <p className="font-medium text-white">{uploadInfo.filename}</p>
              <p>{uploadInfo.rows} rows · {uploadInfo.columns.length} columns</p>
              <p className="text-white/50 mt-1">{uploadInfo.columns.join(", ")}</p>
            </div>
          )}
        </section>

        {/* Ask section */}
        <section className="space-y-3">
          <h2 className="text-white/80 text-sm font-medium uppercase tracking-wide">
            2. Ask a question
          </h2>
          <div className="flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleAsk()}
              placeholder="e.g. what are the top 5 countries by quantity?"
              disabled={!uploadInfo}
              className="flex-1 rounded-full bg-white/10 border border-white/15 px-5 py-3 text-white placeholder:text-white/40 outline-none focus:border-white/30 disabled:opacity-50"
            />
            <LiquidMetalButton
              icon={<Send className="w-4 h-4" />}
              metalConfig={{ colorBack: "#16a34a", colorTint: "#86efac" }}
              onClick={handleAsk}
              disabled={!uploadInfo || asking}
            >
              {asking ? "Thinking..." : "Ask"}
            </LiquidMetalButton>
          </div>
        </section>

        {error && (
          <div className="text-red-300 bg-red-950/40 border border-red-500/30 rounded-lg p-4 text-sm">
            {error}
          </div>
        )}

        {/* History */}
        {history.length > 0 && (
          <section className="space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-white/80 text-sm font-medium uppercase tracking-wide">
                History ({history.length})
              </h2>
              <button
                onClick={clearHistory}
                className="flex items-center gap-1 text-xs text-white/40 hover:text-red-300 transition-colors"
              >
                <Trash2 className="w-3 h-3" />
                Clear
              </button>
            </div>

            <div className="space-y-4">
              {history.map((entry) => (
                <div
                  key={entry.id}
                  className="bg-white/5 border border-white/10 rounded-lg p-5 space-y-2"
                >
                  <div className="flex items-baseline justify-between gap-4">
                    <p className="text-white font-medium">{entry.question}</p>
                    <span className="text-xs text-white/30 whitespace-nowrap">
                      {new Date(entry.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  <p className="text-white/70 text-xs">
                    {entry.cached && <span className="mr-2">(cached)</span>}
                    {entry.model_used && <span>via {entry.model_used}</span>}
                  </p>
                  <div className="text-white/90 whitespace-pre-wrap text-sm">
                    {entry.answer}
                  </div>
                  {entry.chart_image && (
                    <img
                      src={`data:image/png;base64,${entry.chart_image}`}
                      alt="Generated chart"
                      className="rounded-lg border border-white/10 w-full mt-2"
                    />
                  )}
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Export */}
        {uploadInfo && (
          <section className="pt-4 border-t border-white/10">
            <LiquidMetalButton
              icon={<Download className="w-4 h-4" />}
              metalConfig={{ colorBack: "#7c3aed", colorTint: "#c4b5fd" }}
              onClick={handleExport}
            >
              Export cleaned data
            </LiquidMetalButton>
          </section>
        )}
      </div>
    </main>
  )
}
