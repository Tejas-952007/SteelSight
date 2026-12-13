import { useState, useRef } from 'react'
import { Upload, Download, ScanLine } from 'lucide-react'
import { displayClass, predictBatch } from '../lib/api'

export function BatchView({ apiReady }) {
  const inputRef = useRef(null)
  const [files, setFiles] = useState([])
  const [shift, setShift] = useState('A')
  const [loading, setLoading] = useState(false)
  const [batch, setBatch] = useState(null)
  const [error, setError] = useState('')

  async function handleRun() {
    if (!files.length || !apiReady) return
    setLoading(true)
    setError('')
    try {
      const data = await predictBatch(files, shift)
      setBatch(data)
    } catch (err) {
      setError(err.message || 'Batch scan failed.')
    } finally {
      setLoading(false)
    }
  }

  function exportCsv() {
    if (!batch?.results?.length) return
    const cols = ['id', 'filename', 'predicted_class', 'confidence', 'anomaly_score', 'status', 'shift', 'latency_ms', 'model_version']
    const rows = [
      cols.join(','),
      ...batch.results.map((r) => cols.map((c) => JSON.stringify(r[c] ?? '')).join(',')),
    ]
    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = 'steelsight_batch_results.csv'
    a.click()
  }

  return (
    <div className="space-y-6">
      <div className="panel-surface rounded-lg p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-base font-semibold text-foundry-text">
              Batch strip queue
            </h2>
            <p className="mt-0.5 text-sm text-foundry-muted">
              Scan multiple hot-rolled steel images in one request and export traceable results.
            </p>
          </div>
          <div className="flex items-center gap-3">
            <select
              value={shift}
              onChange={(e) => setShift(e.target.value)}
              className="rounded-md border border-foundry-border bg-foundry-bg px-3 py-2 font-mono text-xs text-foundry-text"
            >
              <option value="A">Shift A</option>
              <option value="B">Shift B</option>
              <option value="C">Shift C</option>
            </select>
            <button
              type="button"
              onClick={handleRun}
              disabled={!files.length || !apiReady || loading}
              className="inline-flex items-center gap-2 rounded-md bg-ambercore px-4 py-2 font-display text-sm font-semibold text-foundry-bg transition-colors hover:bg-ambercore-hover disabled:opacity-45"
            >
              <ScanLine className="h-4 w-4" />
              {loading ? `Scanning ${files.length}…` : `Scan ${files.length || ''} strips`}
            </button>
          </div>
        </div>

        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            setFiles(Array.from(e.dataTransfer.files || []))
          }}
          className="mt-5 flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-foundry-border bg-foundry-bg py-10 transition-colors hover:border-ambercore/70"
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff"
            className="hidden"
            onChange={(e) => setFiles(Array.from(e.target.files || []))}
          />
          <Upload className="mb-2 h-6 w-6 text-foundry-muted" />
          <p className="text-sm text-foundry-text">
            {files.length ? `${files.length} strip(s) queued` : 'Drop multiple images or click to browse'}
          </p>
          <p className="mt-1 font-mono text-[11px] text-foundry-muted">
            {files.slice(0, 4).map((f) => f.name).join(', ')}
            {files.length > 4 ? ` +${files.length - 4} more` : ''}
          </p>
        </div>

        {error && (
          <p className="mt-3 rounded border border-[#E5484D]/40 bg-[#E5484D]/10 px-3 py-2 text-xs text-[#F68F92]">
            {error}
          </p>
        )}
      </div>

      {batch && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <div className="panel-surface rounded-lg p-4">
              <div className="text-xs text-foundry-muted">Total scanned</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums">{batch.total}</div>
            </div>
            <div className="panel-surface rounded-lg p-4">
              <div className="text-xs text-foundry-muted">Defective</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#F68F92]">
                {batch.defective_count}
              </div>
            </div>
            <div className="panel-surface rounded-lg p-4">
              <div className="text-xs text-foundry-muted">Manual review</div>
              <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#F5CB6C]">
                {batch.manual_review_count}
              </div>
            </div>
            <div className="panel-surface flex items-center justify-center rounded-lg p-4">
              <button
                type="button"
                onClick={exportCsv}
                className="inline-flex items-center gap-2 rounded-md border border-foundry-border bg-foundry-elevated px-4 py-2 font-display text-sm font-medium text-foundry-text hover:border-ambercore hover:text-ambercore"
              >
                <Download className="h-4 w-4" />
                Export CSV
              </button>
            </div>
          </div>

          <div className="panel-surface overflow-x-auto rounded-lg">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-foundry-border font-mono text-[11px] uppercase tracking-wider text-foundry-muted">
                <tr>
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">File</th>
                  <th className="px-4 py-3">Defect</th>
                  <th className="px-4 py-3">Confidence</th>
                  <th className="px-4 py-3">Anomaly</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-foundry-border">
                {batch.results.map((r) => (
                  <tr key={r.id} className="hover:bg-foundry-elevated/60">
                    <td className="px-4 py-3 font-mono text-xs text-foundry-muted">#{r.id}</td>
                    <td className="max-w-[200px] truncate px-4 py-3 font-mono text-xs">{r.filename}</td>
                    <td className="px-4 py-3 font-medium">{displayClass(r.predicted_class)}</td>
                    <td className="px-4 py-3 font-mono tabular-nums">{(r.confidence * 100).toFixed(1)}%</td>
                    <td className="px-4 py-3 font-mono tabular-nums text-foundry-muted">
                      {r.anomaly_score != null ? r.anomaly_score.toFixed(3) : '—'}
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px]">
                      <span
                        className={
                          r.status === 'MANUAL_REVIEW' ? 'text-[#F5CB6C]' : 'text-[#F68F92]'
                        }
                      >
                        {r.status.replace('_', ' ')}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-foundry-muted">
                      {r.latency_ms.toFixed(0)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
