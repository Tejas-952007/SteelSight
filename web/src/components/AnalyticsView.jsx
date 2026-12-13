import { useEffect, useState } from 'react'
import { Download, FileText, RefreshCw } from 'lucide-react'
import { API_URL, displayClass, fetchHistory, fetchStats } from '../lib/api'

export function AnalyticsView({ apiReady }) {
  const [stats, setStats] = useState(null)
  const [history, setHistory] = useState([])
  const [shiftFilter, setShiftFilter] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [lotId, setLotId] = useState('SS-LOT-PUNE-01')

  async function load() {
    if (!apiReady) return
    try {
      const [s, h] = await Promise.all([
        fetchStats(),
        fetchHistory({ limit: 200, shift: shiftFilter, status: statusFilter }),
      ])
      setStats(s)
      setHistory(h)
    } catch {
      /* ignore transient */
    }
  }

  useEffect(() => {
    load()
  }, [apiReady, shiftFilter, statusFilter])

  const total = stats?.total_inspections || 0
  const defectRate = total ? ((stats.defective_count / total) * 100).toFixed(1) : '0.0'
  const maxClassCount = Math.max(1, ...(stats?.by_class || []).map((c) => c.count))

  return (
    <div className="space-y-6">
      {/* KPI Grid */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="panel-surface rounded-lg p-5">
          <div className="text-xs text-foundry-muted">Total inspections</div>
          <div className="mt-1.5 font-mono text-3xl font-semibold tabular-nums">{total}</div>
        </div>
        <div className="panel-surface rounded-lg p-5">
          <div className="text-xs text-foundry-muted">Defective rate</div>
          <div className="mt-1.5 font-mono text-3xl font-semibold tabular-nums text-ambercore">
            {defectRate}%
          </div>
        </div>
        <div className="panel-surface rounded-lg p-5">
          <div className="text-xs text-foundry-muted">Manual review rate</div>
          <div className="mt-1.5 font-mono text-3xl font-semibold tabular-nums text-[#F5CB6C]">
            {(stats?.manual_review_rate_pct || 0).toFixed(1)}%
          </div>
        </div>
        <div className="panel-surface rounded-lg p-5">
          <div className="text-xs text-foundry-muted">Mean latency</div>
          <div className="mt-1.5 font-mono text-3xl font-semibold tabular-nums">
            {(stats?.avg_latency_ms || 0).toFixed(0)} <span className="text-base text-foundry-muted">ms</span>
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="panel-surface rounded-lg p-5">
          <h3 className="mb-4 font-display text-sm font-semibold text-foundry-text">
            Daily defect rate (%)
          </h3>
          {!stats?.daily?.length ? (
            <p className="py-10 text-center text-sm text-foundry-muted">No logged scans yet.</p>
          ) : (
            <div className="flex h-48 items-end gap-3 border-b border-foundry-border pb-2">
              {stats.daily.map((d) => (
                <div key={d.date} className="flex flex-1 flex-col items-center gap-1.5">
                  <span className="font-mono text-[10px] text-foundry-muted">
                    {d.defect_rate_pct.toFixed(0)}%
                  </span>
                  <div className="w-full max-w-[44px] rounded-t bg-foundry-bg h-36 flex items-end overflow-hidden">
                    <div
                      className="w-full rounded-t bg-ambercore transition-all duration-300"
                      style={{ height: `${Math.max(4, d.defect_rate_pct)}%` }}
                    />
                  </div>
                  <span className="font-mono text-[10px] text-foundry-muted">{d.date.slice(5)}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="panel-surface rounded-lg p-5">
          <h3 className="mb-4 font-display text-sm font-semibold text-foundry-text">
            Defects by class
          </h3>
          {!stats?.by_class?.length ? (
            <p className="py-10 text-center text-sm text-foundry-muted">No logged scans yet.</p>
          ) : (
            <div className="space-y-3">
              {stats.by_class.map((c) => (
                <div key={c.defect_class}>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-foundry-text">{displayClass(c.defect_class)}</span>
                    <span className="font-mono tabular-nums text-foundry-muted">{c.count}</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-foundry-bg">
                    <div
                      className="h-full rounded-full bg-[#4E6B8A]"
                      style={{ width: `${(c.count / maxClassCount) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Log Table */}
      <div className="panel-surface rounded-lg">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-foundry-border px-5 py-4">
          <h3 className="font-display text-sm font-semibold text-foundry-text">Inspection log</h3>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={shiftFilter}
              onChange={(e) => setShiftFilter(e.target.value)}
              className="rounded border border-foundry-border bg-foundry-bg px-2.5 py-1.5 font-mono text-xs text-foundry-text"
            >
              <option value="">All shifts</option>
              <option value="A">Shift A</option>
              <option value="B">Shift B</option>
              <option value="C">Shift C</option>
            </select>
            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded border border-foundry-border bg-foundry-bg px-2.5 py-1.5 font-mono text-xs text-foundry-text"
            >
              <option value="">All statuses</option>
              <option value="DEFECTIVE">Defective</option>
              <option value="MANUAL_REVIEW">Manual Review</option>
            </select>
            <button
              type="button"
              onClick={load}
              className="rounded border border-foundry-border bg-foundry-bg p-1.5 text-foundry-muted hover:text-foundry-text"
              title="Refresh"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
            <a
              href={`${API_URL}/export/csv`}
              className="inline-flex items-center gap-1.5 rounded border border-foundry-border bg-foundry-elevated px-3 py-1.5 font-mono text-xs text-foundry-text hover:border-ambercore hover:text-ambercore"
            >
              <Download className="h-3.5 w-3.5" />
              CSV
            </a>
            <input
              value={lotId}
              onChange={(e) => setLotId(e.target.value)}
              placeholder="Lot / Coil ID"
              className="w-36 rounded border border-foundry-border bg-foundry-bg px-2.5 py-1.5 font-mono text-xs text-foundry-text focus:border-ambercore focus:outline-none"
            />
            <a
              href={`${API_URL}/export/pdf?${new URLSearchParams({ ...(shiftFilter ? { shift: shiftFilter } : {}), ...(statusFilter ? { status: statusFilter } : {}), ...(lotId.trim() ? { lot_id: lotId.trim() } : {}) }).toString()}`}
              className="inline-flex items-center gap-1.5 rounded bg-ambercore px-3 py-1.5 font-mono text-xs font-semibold text-foundry-bg hover:bg-ambercore-hover"
            >
              <FileText className="h-3.5 w-3.5" />
              PDF Lot Report
            </a>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-foundry-border font-mono text-[11px] uppercase tracking-wider text-foundry-muted">
              <tr>
                <th className="px-4 py-3">ID</th>
                <th className="px-4 py-3">Shift</th>
                <th className="px-4 py-3">File</th>
                <th className="px-4 py-3">Class</th>
                <th className="px-4 py-3">Confidence</th>
                <th className="px-4 py-3">Anomaly</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3 text-right">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-foundry-border">
              {history.length === 0 ? (
                <tr>
                  <td colSpan={8} className="px-4 py-8 text-center text-sm text-foundry-muted">
                    No records matching filters.
                  </td>
                </tr>
              ) : (
                history.map((r) => (
                  <tr key={r.id} className="hover:bg-foundry-elevated/60">
                    <td className="px-4 py-2.5 font-mono text-xs text-foundry-muted">#{r.id}</td>
                    <td className="px-4 py-2.5 font-mono text-xs">{r.shift}</td>
                    <td className="max-w-[180px] truncate px-4 py-2.5 font-mono text-xs">
                      {r.filename}
                    </td>
                    <td className="px-4 py-2.5">{displayClass(r.predicted_class)}</td>
                    <td className="px-4 py-2.5 font-mono tabular-nums">
                      {(r.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 font-mono tabular-nums text-foundry-muted">
                      {r.anomaly_score != null ? r.anomaly_score.toFixed(3) : '—'}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px]">
                      <span
                        className={
                          r.status === 'MANUAL_REVIEW' ? 'text-[#F5CB6C]' : 'text-[#F68F92]'
                        }
                      >
                        {r.status.replace('_', ' ')}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-foundry-muted">
                      {r.latency_ms.toFixed(0)} ms
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
