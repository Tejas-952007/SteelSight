import { displayClass } from '../lib/api'

export function BenchmarksView({ benchmarks }) {
  const hog = benchmarks?.hog_svm
  const res = benchmarks?.resnet18
  const pc = benchmarks?.patchcore
  const eda = benchmarks?.eda

  const models = [
    hog && { label: 'HOG + SVM (baseline)', ...hog },
    res && { label: 'ResNet18 (GPU, ImageNet)', ...res },
  ].filter(Boolean)

  return (
    <div className="space-y-6">
      <div className="panel-surface overflow-x-auto rounded-lg">
        <div className="border-b border-foundry-border px-5 py-4">
          <h2 className="font-display text-sm font-semibold text-foundry-text">
            Verified test-set benchmarks (NEU-DET, n=270, stratified 70/15/15)
          </h2>
        </div>
        <table className="w-full text-left text-sm">
          <thead className="border-b border-foundry-border font-mono text-[11px] uppercase tracking-wider text-foundry-muted">
            <tr>
              <th className="px-5 py-3">Model</th>
              <th className="px-5 py-3">Version</th>
              <th className="px-5 py-3">Accuracy</th>
              <th className="px-5 py-3">Macro Recall</th>
              <th className="px-5 py-3">Macro F1</th>
              <th className="px-5 py-3 text-right">Mean / P95 Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-foundry-border">
            {models.map((m) => (
              <tr key={m.label}>
                <td className="px-5 py-3.5 font-medium">{m.label}</td>
                <td className="px-5 py-3.5 font-mono text-xs text-foundry-muted">{m.model_version}</td>
                <td className="px-5 py-3.5 font-mono font-semibold tabular-nums">
                  {(m.accuracy * 100).toFixed(2)}%
                </td>
                <td className="px-5 py-3.5 font-mono tabular-nums text-ambercore">
                  {(m.macro_recall * 100).toFixed(2)}%
                </td>
                <td className="px-5 py-3.5 font-mono tabular-nums">
                  {(m.macro_f1 * 100).toFixed(2)}%
                </td>
                <td className="px-5 py-3.5 text-right font-mono tabular-nums text-foundry-muted">
                  {m.latency_ms.mean.toFixed(1)} ms / {m.latency_ms.p95.toFixed(1)} ms
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {hog?.per_class && (
        <div className="panel-surface rounded-lg p-5">
          <h3 className="mb-4 font-display text-sm font-semibold text-foundry-text">
            Per-class recall comparison (HOG+SVM vs ResNet18)
          </h3>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {Object.keys(hog.per_class).map((cls) => (
              <div key={cls} className="rounded-md border border-foundry-border bg-foundry-bg p-3.5">
                <div className="mb-2 text-xs font-medium text-foundry-text">
                  {displayClass(cls)}
                </div>
                <div className="space-y-2 font-mono text-[11px] tabular-nums">
                  <div className="flex justify-between">
                    <span className="text-foundry-muted">HOG+SVM</span>
                    <span>{(hog.per_class[cls].recall * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-foundry-muted">ResNet18</span>
                    <span className="text-ambercore">
                      {res?.per_class?.[cls]
                        ? `${(res.per_class[cls].recall * 100).toFixed(1)}%`
                        : '—'}
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {pc && (
          <div className="panel-surface rounded-lg p-5">
            <h3 className="mb-3 font-display text-sm font-semibold text-foundry-text">
              PatchCore anomaly memory bank
            </h3>
            <dl className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div>
                <dt className="text-foundry-muted">Memory patches</dt>
                <dd className="mt-0.5 text-foundry-text">{pc.memory_bank_patches}</dd>
              </div>
              <div>
                <dt className="text-foundry-muted">Embedding dim</dt>
                <dd className="mt-0.5 text-foundry-text">{pc.embedding_dim}</dd>
              </div>
              <div>
                <dt className="text-foundry-muted">Calibrated threshold</dt>
                <dd className="mt-0.5 text-ambercore">{pc.threshold}</dd>
              </div>
              <div>
                <dt className="text-foundry-muted">Reference set</dt>
                <dd className="mt-0.5 text-foundry-text">
                  {pc.is_synthetic_reference ? 'Synthetic demo' : 'Plant OK strips'}
                </dd>
              </div>
            </dl>
            {pc.is_synthetic_reference && (
              <p className="mt-4 rounded border border-[#E5A926]/35 bg-[#E5A926]/10 px-3 py-2 text-xs text-[#F5CB6C]">
                Demo reference bank active. Refit with real defect-free steel strip images before
                production deployment.
              </p>
            )}
          </div>
        )}

        {eda && (
          <div className="panel-surface rounded-lg p-5">
            <h3 className="mb-3 font-display text-sm font-semibold text-foundry-text">
              Dataset leakage audit
            </h3>
            <dl className="grid grid-cols-2 gap-3 font-mono text-xs">
              <div>
                <dt className="text-foundry-muted">Total images</dt>
                <dd className="mt-0.5 text-foundry-text">{eda.total_images}</dd>
              </div>
              <div>
                <dt className="text-foundry-muted">Corrupt files</dt>
                <dd className="mt-0.5 text-[#75D4A5]">{eda.corrupt_files.length}</dd>
              </div>
              <div>
                <dt className="text-foundry-muted">Train/Test overlap</dt>
                <dd className="mt-0.5 text-[#75D4A5]">{eda.cross_split_duplicate_hashes.train_test}</dd>
              </div>
              <div>
                <dt className="text-foundry-muted">Train/Val overlap</dt>
                <dd className="mt-0.5 text-[#F5CB6C]">{eda.cross_split_duplicate_hashes.train_val}</dd>
              </div>
            </dl>
          </div>
        )}
      </div>
    </div>
  )
}
