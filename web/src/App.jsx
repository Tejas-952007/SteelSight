import { useEffect, useState } from 'react'
import { ScanLine, Layers, BarChart3, ShieldCheck } from 'lucide-react'
import { Logo } from './components/Logo'
import { InspectView } from './components/InspectView'
import { BatchView } from './components/BatchView'
import { AnalyticsView } from './components/AnalyticsView'
import { BenchmarksView } from './components/BenchmarksView'
import { fetchBenchmarks, fetchHealth, fetchSamples } from './lib/api'

const NAV_ITEMS = [
  { id: 'inspect', label: 'Inspect', icon: ScanLine },
  { id: 'batch', label: 'Batch scan', icon: Layers },
  { id: 'analytics', label: 'Analytics & log', icon: BarChart3 },
  { id: 'benchmarks', label: 'Benchmarks', icon: ShieldCheck },
]

export default function App() {
  const [tab, setTab] = useState('inspect')
  const [health, setHealth] = useState(null)
  const [samples, setSamples] = useState([])
  const [benchmarks, setBenchmarks] = useState({})

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
    fetchSamples().then(setSamples).catch(() => {})
    fetchBenchmarks().then(setBenchmarks).catch(() => {})
  }, [])

  const apiReady = Boolean(health?.model_loaded)

  return (
    <div className="min-h-screen bg-foundry-bg text-foundry-text">
      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b border-foundry-border bg-foundry-bg/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1280px] items-center justify-between gap-4 px-5 py-3.5">
          <Logo />

          <div className="flex items-center gap-2.5 font-mono text-[11px]">
            <span className="inline-flex items-center gap-2 rounded-full border border-foundry-border bg-foundry-surface px-3 py-1">
              <span
                className={`h-2 w-2 rounded-full ${apiReady ? 'bg-[#30A46C]' : 'bg-[#E5484D]'}`}
              />
              {apiReady ? `Model ready · ${health.device.toUpperCase()}` : 'API offline'}
            </span>
            {apiReady && (
              <span className="hidden rounded-full border border-foundry-border bg-foundry-surface px-3 py-1 text-foundry-muted sm:inline-block">
                {health.model_version}
              </span>
            )}
          </div>
        </div>

        {/* Single-accent Tab Bar */}
        <nav className="mx-auto flex max-w-[1280px] gap-6 overflow-x-auto px-5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = tab === item.id
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`inline-flex shrink-0 items-center gap-2 border-b-2 pb-3 pt-1 font-display text-sm font-medium transition-colors ${
                  active
                    ? 'border-ambercore text-foundry-text'
                    : 'border-transparent text-foundry-muted hover:text-foundry-text'
                }`}
              >
                <Icon className="h-4 w-4" />
                {item.label}
              </button>
            )
          })}
        </nav>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-[1280px] px-5 py-7">
        {tab === 'inspect' && <InspectView samples={samples} apiReady={apiReady} />}
        {tab === 'batch' && <BatchView apiReady={apiReady} />}
        {tab === 'analytics' && <AnalyticsView apiReady={apiReady} />}
        {tab === 'benchmarks' && <BenchmarksView benchmarks={benchmarks} />}
      </main>
    </div>
  )
}
