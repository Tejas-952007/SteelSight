import { useState, useRef, useEffect } from 'react'
import { Upload, ScanLine, AlertTriangle, CheckCircle2, Clock, Layers, FileText, Play, Square, Radio } from 'lucide-react'
import { API_URL, DEFECT_LABELS, displayClass, predictSingle, submitReview } from '../lib/api'
import { SteelForgeVisualizer } from './SteelForgeVisualizer'

function VerdictBadge({ status }) {
  const styles = {
    DEFECTIVE: 'bg-[#E5484D]/15 text-[#F68F92] border-[#E5484D]/40',
    MANUAL_REVIEW: 'bg-[#E5A926]/15 text-[#F5CB6C] border-[#E5A926]/40',
    OK: 'bg-[#30A46C]/15 text-[#75D4A5] border-[#30A46C]/40',
  }
  const Icon = status === 'MANUAL_REVIEW' ? AlertTriangle : CheckCircle2
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-mono text-[11px] font-semibold tracking-wider ${
        styles[status] || styles.MANUAL_REVIEW
      }`}
    >
      <Icon className="h-3.5 w-3.5" />
      {status.replace('_', ' ')}
    </span>
  )
}

export function InspectView({ samples, apiReady }) {
  const fileInputRef = useRef(null)
  const [shift, setShift] = useState('A')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [activeSample, setActiveSample] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [viewMode, setViewMode] = useState('split') // split | slider
  const [sliderPct, setSliderPct] = useState(50)
  const [simRunning, setSimRunning] = useState(false)
  const [simCount, setSimCount] = useState(0)
  const simIdxRef = useRef(0)

  // Manual review form
  const [reviewer, setReviewer] = useState('Shift Supervisor')
  const [correctedClass, setCorrectedClass] = useState('crazing')
  const [note, setNote] = useState('')
  const [reviewMsg, setReviewMsg] = useState('')

  useEffect(() => {
    if (!simRunning || !apiReady || !samples.length) return
    let cancelled = false

    async function stepSim() {
      if (cancelled) return
      const sample = samples[simIdxRef.current % samples.length]
      simIdxRef.current += 1
      const fullUrl = `${API_URL}${sample.url}`
      try {
        setLoading(true)
        setActiveSample(sample.defect_class)
        setPreviewUrl(fullUrl)
        const res = await fetch(fullUrl)
        const blob = await res.blob()
        const file = new File([blob], sample.filename, { type: blob.type || 'image/jpeg' })
        setSelectedFile(file)
        const data = await predictSingle(file, shift, true)
        if (!cancelled) {
          setResult(data)
          setCorrectedClass(data.predicted_class)
          setSimCount((c) => c + 1)
        }
      } catch (err) {
        if (!cancelled) setError(err.message || 'Simulation step failed.')
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    stepSim()
    const timer = setInterval(stepSim, 1800)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [simRunning, apiReady, samples, shift])

  function handleFile(file) {
    if (!file) return
    setError('')
    setReviewMsg('')
    setActiveSample(null)
    setSelectedFile(file)
    setPreviewUrl(URL.createObjectURL(file))
  }

  async function handleSelectSample(sample) {
    setError('')
    setReviewMsg('')
    setActiveSample(sample.defect_class)
    const fullUrl = `${API_URL}${sample.url}`
    try {
      const res = await fetch(fullUrl)
      const blob = await res.blob()
      const file = new File([blob], sample.filename, { type: blob.type || 'image/jpeg' })
      setSelectedFile(file)
      setPreviewUrl(fullUrl)
    } catch {
      setError('Could not load sample strip from API.')
    }
  }

  async function handleInspect() {
    if (!selectedFile || !apiReady) return
    setLoading(true)
    setError('')
    setReviewMsg('')
    try {
      const data = await predictSingle(selectedFile, shift, true)
      setResult(data)
      setCorrectedClass(data.predicted_class)
    } catch (err) {
      setError(err.message || 'Inspection failed.')
    } finally {
      setLoading(false)
    }
  }

  async function handleSaveReview(e) {
    e.preventDefault()
    if (!result) return
    setReviewMsg('')
    try {
      await submitReview(result.id, {
        reviewer,
        corrected_class: correctedClass,
        note,
      })
      setReviewMsg(`Saved correction (#${result.id} → ${displayClass(correctedClass)})`)
      setNote('')
    } catch (err) {
      setError(err.message || 'Failed to save review.')
    }
  }

  const heatmapSrc = result?.heatmap_b64 ? `data:image/png;base64,${result.heatmap_b64}` : null

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Left Control Column */}
      <div className="space-y-5 lg:col-span-4">
        <div className="panel-surface rounded-lg p-5">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold text-foundry-text">Input strip</h2>
            <div className="flex items-center gap-1 rounded border border-foundry-border bg-foundry-bg p-0.5 font-mono text-[11px]">
              {['A', 'B', 'C'].map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => setShift(s)}
                  className={`rounded px-2 py-0.5 transition-colors ${
                    shift === s
                      ? 'bg-ambercore text-foundry-bg font-semibold'
                      : 'text-foundry-muted hover:text-foundry-text'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              handleFile(e.dataTransfer.files?.[0])
            }}
            onClick={() => fileInputRef.current?.click()}
            className="group relative flex min-h-[210px] cursor-pointer flex-col items-center justify-center overflow-hidden rounded-md border border-dashed border-foundry-border bg-foundry-bg transition-colors hover:border-ambercore/70"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            {previewUrl ? (
              <>
                <img
                  src={previewUrl}
                  alt="Selected steel strip"
                  className="h-[220px] w-full object-contain bg-black/50"
                />
                {loading && (
                  <div className="animate-scan pointer-events-none absolute inset-x-0 top-0 h-1 bg-ambercore shadow-[0_0_18px_rgba(224,122,34,0.9)]" />
                )}
              </>
            ) : (
              <div className="px-4 text-center">
                <Upload className="mx-auto mb-2.5 h-6 w-6 text-foundry-muted transition-colors group-hover:text-ambercore" />
                <p className="text-sm font-medium text-foundry-text">Drop hot-rolled strip image</p>
                <p className="mt-1 font-mono text-[11px] text-foundry-muted">PNG, JPG, BMP, TIFF · 200×200</p>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={handleInspect}
            disabled={!selectedFile || !apiReady || loading || simRunning}
            className="mt-4 flex w-full items-center justify-center gap-2 rounded-md bg-ambercore px-4 py-2.5 font-display text-sm font-semibold text-foundry-bg transition-colors hover:bg-ambercore-hover disabled:cursor-not-allowed disabled:opacity-45"
          >
            <ScanLine className="h-4 w-4" />
            {loading ? 'Scanning surface…' : 'Run inspection'}
          </button>

          {samples.length > 0 && (
            <button
              type="button"
              onClick={() => setSimRunning((v) => !v)}
              disabled={!apiReady}
              className={`mt-2.5 flex w-full items-center justify-center gap-2 rounded-md border px-4 py-2 font-mono text-xs font-medium transition-colors ${
                simRunning
                  ? 'border-[#E5484D]/60 bg-[#E5484D]/15 text-[#F68F92]'
                  : 'border-foundry-border bg-foundry-bg text-foundry-text hover:border-ambercore hover:text-ambercore'
              }`}
            >
              {simRunning ? <Square className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {simRunning ? `Stop line simulation (${simCount} scanned)` : 'Start live line simulation'}
            </button>
          )}

          {error && (
            <p className="mt-3 rounded border border-[#E5484D]/40 bg-[#E5484D]/10 px-3 py-2 text-xs text-[#F68F92]">
              {error}
            </p>
          )}
        </div>

        {/* 1-Click NEU Test Strips */}
        {samples.length > 0 && (
          <div className="panel-surface rounded-lg p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="font-display text-xs font-semibold text-foundry-text">
                Held-out test strips
              </h3>
              <span className="font-mono text-[10px] text-foundry-muted">NEU-DET</span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              {samples.map((s) => (
                <button
                  key={s.defect_class}
                  type="button"
                  onClick={() => handleSelectSample(s)}
                  className={`group overflow-hidden rounded border text-left transition-colors ${
                    activeSample === s.defect_class
                      ? 'border-ambercore'
                      : 'border-foundry-border hover:border-foundry-muted'
                  }`}
                >
                  <img
                    src={`${API_URL}${s.url}`}
                    alt={displayClass(s.defect_class)}
                    className="h-14 w-full object-cover grayscale transition-transform duration-200 group-hover:scale-105"
                  />
                  <div className="truncate bg-foundry-bg px-1.5 py-1 font-mono text-[10px] text-foundry-muted group-hover:text-foundry-text">
                    {displayClass(s.defect_class)}
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Right Inspection Stage */}
      <div className="space-y-5 lg:col-span-8">
        {!result ? (
          <div className="panel-surface relative flex min-h-[460px] flex-col items-center justify-end overflow-hidden rounded-lg px-6 pb-8 text-center">
            <SteelForgeVisualizer />
            <div className="relative z-10 flex flex-col items-center rounded-lg border border-foundry-border/80 bg-foundry-bg/85 px-6 py-4 backdrop-blur-md">
              <div className="mb-2 flex items-center gap-2">
                <Layers className="h-4 w-4 text-ambercore" />
                <h2 className="font-display text-base font-semibold text-foundry-text">
                  Ready for surface inspection
                </h2>
              </div>
              <p className="max-w-md text-xs leading-relaxed text-foundry-muted">
                Select a held-out NEU-DET strip, drop a plant camera frame, or start the live line
                simulation on the left to inspect defect localization and PatchCore anomaly score.
              </p>
            </div>
          </div>
        ) : (
          <>
            {/* Verdict Summary Strip */}
            <div className="panel-surface rounded-lg p-5">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-foundry-border pb-4">
                <div>
                  <div className="text-xs text-foundry-muted">Detected defect class</div>
                  <div className="mt-0.5 font-display text-2xl font-bold tracking-tight text-foundry-text">
                    {displayClass(result.predicted_class)}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2.5">
                  {simRunning && (
                    <span className="inline-flex items-center gap-1.5 rounded border border-[#E5484D]/45 bg-[#E5484D]/15 px-2.5 py-1 font-mono text-[10px] font-semibold tracking-wider text-[#F68F92]">
                      <Radio className="h-3 w-3 animate-pulse" />
                      PLC REJECT SIGNAL
                    </span>
                  )}
                  <a
                    href={`${API_URL}/export/pdf/single/${result.id}`}
                    className="inline-flex items-center gap-1.5 rounded border border-foundry-border bg-foundry-elevated px-3 py-1.5 font-mono text-[11px] font-medium text-foundry-text transition-colors hover:border-ambercore hover:text-ambercore"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    Certificate PDF
                  </a>
                  <VerdictBadge status={result.status} />
                </div>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-4">
                <div>
                  <div className="text-[11px] text-foundry-muted">Confidence</div>
                  <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-foundry-text">
                    {(result.confidence * 100).toFixed(1)}%
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-foundry-bg">
                    <div
                      className="h-full rounded-full bg-ambercore transition-all duration-300"
                      style={{ width: `${Math.min(100, result.confidence * 100)}%` }}
                    />
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-foundry-muted">
                    Anomaly score{' '}
                    {result.anomaly_threshold != null && (
                      <span className="font-mono text-[10px]">
                        (thr {result.anomaly_threshold.toFixed(2)})
                      </span>
                    )}
                  </div>
                  <div
                    className={`mt-1 font-mono text-xl font-semibold tabular-nums ${
                      result.anomaly_score != null &&
                      result.anomaly_threshold != null &&
                      result.anomaly_score > result.anomaly_threshold
                        ? 'text-[#F5CB6C]'
                        : 'text-foundry-text'
                    }`}
                  >
                    {result.anomaly_score != null ? result.anomaly_score.toFixed(3) : '—'}
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-foundry-muted">Inference time</div>
                  <div className="mt-1 flex items-center gap-1.5 font-mono text-xl font-semibold tabular-nums text-foundry-text">
                    <Clock className="h-4 w-4 text-foundry-muted" />
                    {result.latency_ms.toFixed(0)} ms
                  </div>
                </div>

                <div>
                  <div className="text-[11px] text-foundry-muted">Traceability</div>
                  <div className="mt-1 font-mono text-sm font-medium text-foundry-text">
                    #{result.id} · Shift {result.shift}
                  </div>
                  <div className="font-mono text-[11px] text-foundry-muted">
                    {result.model_version}
                  </div>
                </div>
              </div>
            </div>

            {/* Visual Localization Stage */}
            <div className="panel-surface rounded-lg p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="font-display text-sm font-semibold text-foundry-text">
                  Grad-CAM defect localization
                </h3>
                <div className="flex items-center gap-1 rounded border border-foundry-border bg-foundry-bg p-0.5 font-mono text-[11px]">
                  <button
                    type="button"
                    onClick={() => setViewMode('split')}
                    className={`rounded px-2.5 py-1 ${
                      viewMode === 'split'
                        ? 'bg-foundry-elevated text-foundry-text'
                        : 'text-foundry-muted hover:text-foundry-text'
                    }`}
                  >
                    Side by side
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('slider')}
                    className={`rounded px-2.5 py-1 ${
                      viewMode === 'slider'
                        ? 'bg-foundry-elevated text-foundry-text'
                        : 'text-foundry-muted hover:text-foundry-text'
                    }`}
                  >
                    Wipe compare
                  </button>
                  <button
                    type="button"
                    onClick={() => setViewMode('blend')}
                    className={`rounded px-2.5 py-1 ${
                      viewMode === 'blend'
                        ? 'bg-foundry-elevated text-ambercore'
                        : 'text-foundry-muted hover:text-foundry-text'
                    }`}
                  >
                    Thermal blend
                  </button>
                </div>
              </div>

              {viewMode === 'split' ? (
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  <div>
                    <img
                      src={previewUrl}
                      alt="Original grayscale"
                      className="aspect-square w-full rounded-md border border-foundry-border object-cover grayscale"
                    />
                    <div className="mt-1.5 font-mono text-[11px] text-foundry-muted">
                      Original grayscale
                    </div>
                  </div>
                  <div>
                    <img
                      src={heatmapSrc}
                      alt="Grad-CAM overlay"
                      className="aspect-square w-full rounded-md border border-foundry-border object-cover"
                    />
                    <div className="mt-1.5 font-mono text-[11px] text-foundry-muted">
                      Grad-CAM heatmap overlay
                    </div>
                  </div>
                </div>
              ) : viewMode === 'blend' ? (
                <div className="mx-auto max-w-[440px]">
                  <div className="relative aspect-square w-full overflow-hidden rounded-md border border-foundry-border">
                    <img
                      src={previewUrl}
                      alt="Original grayscale"
                      className="h-full w-full object-cover grayscale"
                    />
                    <img
                      src={heatmapSrc}
                      alt="Grad-CAM thermal blend"
                      className="absolute inset-0 h-full w-full object-cover mix-blend-screen transition-opacity duration-200"
                      style={{ opacity: sliderPct / 100 }}
                    />
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="100"
                    value={sliderPct}
                    onChange={(e) => setSliderPct(Number(e.target.value))}
                    className="mt-3 w-full accent-ambercore"
                    aria-label="Thermal heatmap blend opacity"
                  />
                  <div className="mt-1 flex justify-between font-mono text-[10px] text-foundry-muted">
                    <span>Raw steel</span>
                    <span>Thermal blend ({sliderPct}%)</span>
                    <span>Full Grad-CAM</span>
                  </div>
                </div>
              ) : (
                <div className="mx-auto max-w-[440px]">
                  <div className="relative aspect-square w-full overflow-hidden rounded-md border border-foundry-border">
                    <img
                      src={heatmapSrc}
                      alt="Grad-CAM overlay"
                      className="h-full w-full object-cover"
                    />
                    <img
                      src={previewUrl}
                      alt="Original grayscale"
                      className="absolute inset-0 h-full w-full object-cover grayscale"
                      style={{ clipPath: `inset(0 ${100 - sliderPct}% 0 0)` }}
                    />
                    <div
                      className="pointer-events-none absolute inset-y-0 w-0.5 bg-ambercore shadow-[0_0_8px_rgba(224,122,34,0.8)]"
                      style={{ left: `${sliderPct}%` }}
                    />
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="100"
                    value={sliderPct}
                    onChange={(e) => setSliderPct(Number(e.target.value))}
                    className="mt-3 w-full accent-ambercore"
                    aria-label="Compare original and heatmap"
                  />
                </div>
              )}
            </div>

            {/* Inline Manual Review Override */}
            <form onSubmit={handleSaveReview} className="panel-surface rounded-lg p-5">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="font-display text-sm font-semibold text-foundry-text">
                  Manual review sign-off
                </h3>
                {reviewMsg && (
                  <span className="font-mono text-xs text-[#75D4A5]">{reviewMsg}</span>
                )}
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <input
                  value={reviewer}
                  onChange={(e) => setReviewer(e.target.value)}
                  placeholder="Reviewer name"
                  className="rounded-md border border-foundry-border bg-foundry-bg px-3 py-2 text-sm text-foundry-text focus:border-ambercore focus:outline-none"
                />
                <select
                  value={correctedClass}
                  onChange={(e) => setCorrectedClass(e.target.value)}
                  className="rounded-md border border-foundry-border bg-foundry-bg px-3 py-2 text-sm text-foundry-text focus:border-ambercore focus:outline-none"
                >
                  {Object.entries(DEFECT_LABELS).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
                <button
                  type="submit"
                  className="rounded-md border border-foundry-border bg-foundry-elevated px-4 py-2 font-display text-sm font-semibold text-foundry-text transition-colors hover:border-ambercore hover:text-ambercore"
                >
                  Save review
                </button>
              </div>
              <input
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="Optional inspection note…"
                className="mt-3 w-full rounded-md border border-foundry-border bg-foundry-bg px-3 py-2 text-sm text-foundry-text focus:border-ambercore focus:outline-none"
              />
            </form>
          </>
        )}
      </div>
    </div>
  )
}
